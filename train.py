import torch
import numpy as np
import argparse
import os
import sys
import time
import datetime
from ts2vec import TS2Vec
import tasks
import datautils
from utils import init_dl_program, name_with_datetime, pkl_save, data_dropout
import json
import matplotlib.pyplot as plt
import shlex
import platform

def save_checkpoint_callback(
    save_every=1,
    unit='epoch'
):
    assert unit in ('epoch', 'iter')
    def callback(model, loss):
        n = model.n_epochs if unit == 'epoch' else model.n_iters
        if n % save_every == 0:
            model.save(f'{run_dir}/model_{n}.pkl')
    return callback

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', help='The dataset name')
    parser.add_argument('run_name', help='The folder name used to save model, output and evaluation metrics. This can be set to any word')
    parser.add_argument('--loader', type=str, required=True, help='The data loader used to load the experimental data. This can be set to UCR, UEA, forecast_csv, forecast_csv_univar, anomaly, or anomaly_coldstart')
    #parser.add_argument('--gpu', type=int, default=0, help='The gpu no. used for training and inference (defaults to 0)')
    parser.add_argument('--gpu', type=int, nargs='+', default=[0], help='GPU indices used for training and inference')
    parser.add_argument('--batch-size', type=int, default=8, help='The batch size (defaults to 8)')
    parser.add_argument('--lr', type=float, default=0.001, help='The learning rate (defaults to 0.001)')
    parser.add_argument('--repr-dims', type=int, default=320, help='The representation dimension (defaults to 320)')
    parser.add_argument('--max-train-length', type=int, default=3000, help='For sequence with a length greater than <max_train_length>, it would be cropped into some sequences, each of which has a length less than <max_train_length> (defaults to 3000)')
    parser.add_argument('--temporal-unit', type=int, default=0, help='Minimum temporal downsampling level for temporal contrast (Note: Instance contrastive loss is still computed at every hierarchy level).')
    parser.add_argument('--iters', type=int, default=None, help='The number of iterations')
    parser.add_argument('--epochs', type=int, default=None, help='The number of epochs')
    parser.add_argument('--save-every', type=int, default=None, help='Save the checkpoint every <save_every> iterations/epochs')
    parser.add_argument('--seed', type=int, default=None, help='The random seed')
    parser.add_argument('--max-threads', type=int, default=None, help='The maximum allowed number of threads used by this process')
    parser.add_argument('--eval', action="store_true", help='Whether to perform evaluation after training')
    parser.add_argument('--eval-protocol',type=str, default='svm', choices=['svm', 'linear', 'knn', 'rf'], help='Classification evaluation protocol (classifier)')
    parser.add_argument('--irregular', type=float, default=0, help='The ratio of missing observations (defaults to 0)')
    args = parser.parse_args()
    
    print("Dataset:", args.dataset)
    print("Arguments:", str(args))
    
    #device = init_dl_program(args.gpu, seed=args.seed, max_threads=args.max_threads)
    #device_name = 'cpu' if args.gpu == -1 else args.gpu
    #device = init_dl_program(device_name, seed=args.seed, max_threads=args.max_threads)

    if args.gpu == [-1]:
        device_name = 'cpu'
    else:
        # Преобразуем номера GPU в CUDA-устройства
        gpu_names = [f'cuda:{gpu_id}' for gpu_id in args.gpu]
        device_name = gpu_names if len(gpu_names) > 1 else gpu_names[0]
    
    # Инициализируем выбранные GPU
    device = init_dl_program(
        device_name,
        seed=args.seed,
        max_threads=args.max_threads
    )
    
    # DataParallel использует первую GPU как основную
    if isinstance(device, list):
        model_device = device[0]
        device_ids = [d.index for d in device]
    else:
        model_device = device
        device_ids = None
        
    print('Loading data... ', end='')
    if args.loader == 'UCR':
        task_type = 'classification'
        train_data, train_labels, test_data, test_labels = datautils.load_UCR(args.dataset)
        
    elif args.loader == 'UEA':
        task_type = 'classification'
        train_data, train_labels, test_data, test_labels = datautils.load_UEA(args.dataset)

    elif args.loader == 'npy':
        task_type = 'classification'
        train_data, train_labels, test_data, test_labels = datautils.load_npy_classification(args.dataset)
        
    elif args.loader == 'forecast_csv':
        task_type = 'forecasting'
        data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols = datautils.load_forecast_csv(args.dataset)
        train_data = data[:, train_slice]
        
    elif args.loader == 'forecast_csv_univar':
        task_type = 'forecasting'
        data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols = datautils.load_forecast_csv(args.dataset, univar=True)
        train_data = data[:, train_slice]
        
    elif args.loader == 'forecast_npy':
        task_type = 'forecasting'
        data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols = datautils.load_forecast_npy(args.dataset)
        train_data = data[:, train_slice]
        
    elif args.loader == 'forecast_npy_univar':
        task_type = 'forecasting'
        data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols = datautils.load_forecast_npy(args.dataset, univar=True)
        train_data = data[:, train_slice]
        
    elif args.loader == 'anomaly':
        task_type = 'anomaly_detection'
        all_train_data, all_train_labels, all_train_timestamps, all_test_data, all_test_labels, all_test_timestamps, delay = datautils.load_anomaly(args.dataset)
        train_data = datautils.gen_ano_train_data(all_train_data)
        
    elif args.loader == 'anomaly_coldstart':
        task_type = 'anomaly_detection_coldstart'
        all_train_data, all_train_labels, all_train_timestamps, all_test_data, all_test_labels, all_test_timestamps, delay = datautils.load_anomaly(args.dataset)
        train_data, _, _, _ = datautils.load_UCR('FordA')
        
    else:
        raise ValueError(f"Unknown loader {args.loader}.")
        
        
    if args.irregular > 0:
        if task_type == 'classification':
            train_data = data_dropout(train_data, args.irregular)
            test_data = data_dropout(test_data, args.irregular)
        else:
            raise ValueError(f"Task type {task_type} is not supported when irregular>0.")
    print('done')
    
    config = dict(
        batch_size=args.batch_size,
        lr=args.lr,
        output_dims=args.repr_dims,
        max_train_length=args.max_train_length,
        temporal_unit=args.temporal_unit
    )
    
    if args.save_every is not None:
        unit = 'epoch' if args.epochs is not None else 'iter'
        config[f'after_{unit}_callback'] = save_checkpoint_callback(args.save_every, unit)

    run_dir = 'training/' + args.dataset + '__' + name_with_datetime(args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    # Save experiment configuration

    # Reconstruct equivalent command line
    command_parts = [sys.executable]
    
    if getattr(sys.flags, 'unbuffered', 0):
        command_parts.append('-u')
    
    command_parts.extend(sys.argv)
    
    command_line = shlex.join(command_parts)
    
    # GPU information
    gpu_names = []
    
    if torch.cuda.is_available():
        gpu_names = [
            torch.cuda.get_device_name(i)
            for i in range(torch.cuda.device_count())
        ]
    
    # Experiment configuration
    run_config = {
        "dataset": args.dataset,
        "run_name": args.run_name,
    
        # All arguments, including defaults
        "arguments": vars(args),
    
        # Original argument tokens
        "argv": sys.argv,
    
        # Reconstructed reproducible command
        "command": command_line,
    
        # Execution environment
        "working_directory": os.getcwd(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    
        # Library versions
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    
        # CUDA information
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_devices": gpu_names,
    }
    
    # Save JSON configuration
    with open(
        os.path.join(run_dir, 'config.json'),
        'w',
        encoding='utf-8'
    ) as f:
        json.dump(
            run_config,
            f,
            ensure_ascii=False,
            indent=4,
            default=str,
        )
    
    # Save command separately
    with open(
        os.path.join(run_dir, 'command.txt'),
        'w',
        encoding='utf-8'
    ) as f:
        f.write(command_line + '\n')
    
    print('\nExperiment configuration saved to:', run_dir)

    
    t = time.perf_counter()
    
    model = TS2Vec(
        input_dims=train_data.shape[-1],
        device=model_device,
        device_ids=device_ids,
        **config
    )
    loss_log = model.fit(
        train_data,
        n_epochs=args.epochs,
        n_iters=args.iters,
        verbose=True
    )
    model.save(f'{run_dir}/model.pkl')

    t = time.perf_counter() - t
    # Форматируем
    training_time = datetime.timedelta(seconds=t)

    print(f"\nTraining time: {datetime.timedelta(seconds=t)}\n")
    
    with open(
        os.path.join(run_dir, 'training_time.txt'),
        'w',
        encoding='utf-8'
    ) as f:
        f.write(f"Training time: {training_time}\n")
        f.write(f"Seconds: {t:.4f}\n")

    # Сохранение истории Loss
    loss_log = np.asarray(loss_log, dtype=np.float64)
    
    # Сохраняем Loss в CSV
    epochs = np.arange(1, len(loss_log) + 1)
    
    loss_history = np.column_stack((epochs, loss_log))
    
    np.savetxt(
        os.path.join(run_dir, 'loss_history.csv'),
        loss_history,
        delimiter=',',
        header='epoch,loss',
        comments='',
        fmt=['%d', '%.10f']
    )
    
    # Построение графика Loss
    if len(loss_log) > 0:
    
        plt.figure(figsize=(10, 6))
    
        plt.plot(
            epochs,
            loss_log,
            linewidth=1.5,
            label='Training Loss'
        )
    
        plt.xlabel('Epoch', fontsize=16)
        plt.ylabel('Loss', fontsize=16)
    
        plt.title(f'TS2Vec Training Loss - {args.dataset}')
    
        plt.grid(True, alpha=0.3)
        plt.legend()
    
        plt.tight_layout()
    
        plt.savefig(
            os.path.join(run_dir, 'loss_curve.png'),
            dpi=300,
            bbox_inches='tight'
        )
    
        plt.close()
    
        print(f"Loss curve saved to {run_dir}/loss_curve.png")
    
    else:
        print("Warning: no completed epochs, loss curve was not created.")


    if args.eval:
        if task_type == 'classification':
    
            # Названия классов
            class_names = None
    
            if args.dataset.startswith("MAFAULDA"):
                class_names = {
                        0: "Normal",
                        1: "Horizontal misalignment",
                        2: "Vertical misalignment",
                        3: "Imbalance",
                        4: "Underhang bearing fault",
                        5: "Overhang bearing fault",
                }
    
            # Оценка классификации
            out, eval_res = tasks.eval_classification(
                model,
                train_data,
                train_labels,
                test_data,
                test_labels,
                output_dir=run_dir,
                eval_protocol=args.eval_protocol,
                class_names=class_names,
            )
        
            # Построение графиков
            tasks.plot_classification_results(
                test_labels,
                eval_res['y_pred'],
                out,
                eval_res['classes'],
                eval_res['target_names'],
                run_dir,
            )
        
            # Сохранение Classification Report
            with open(
                os.path.join(run_dir, 'classification_report.txt'),
                'w',
                encoding='utf-8'
            ) as f:
                f.write(eval_res['classification_report_text'])
        
            # Сохранение структурированных метрик в JSON
            metrics_to_save = {
                'acc': eval_res['acc'],
                'auprc': eval_res['auprc'],
                'roc_auc_ovr_macro': eval_res['roc_auc_ovr_macro'],
                'roc_auc_ovr_weighted': eval_res['roc_auc_ovr_weighted'],
                'roc_auc_ovr_micro': eval_res['roc_auc_ovr_micro'],
                'roc_auc_per_class': eval_res['roc_auc_per_class'],
                'classification_report': eval_res['classification_report'],
            }
        
            with open(
                os.path.join(run_dir, 'classification_metrics.json'),
                'w',
                encoding='utf-8'
            ) as f:
                json.dump(
                    metrics_to_save,
                    f,
                    ensure_ascii=False,
                    indent=4,
                )
        
            # Вывод результатов
            print('\n========== CLASSIFICATION REPORT ==========')
            print(eval_res['classification_report_text'])
        
            print('\n========== ROC-AUC ==========')
            print('Macro ROC-AUC:', eval_res['roc_auc_ovr_macro'])
            print('Weighted ROC-AUC:', eval_res['roc_auc_ovr_weighted'])
            print('Micro ROC-AUC:', eval_res['roc_auc_ovr_micro'])
        
            print('\nROC-AUC per class:')
            for name, value in eval_res['roc_auc_per_class'].items():
                print(f'{name}: {value}')
        
        elif task_type == 'forecasting':
            out, eval_res = tasks.eval_forecasting(model, data, train_slice, valid_slice, test_slice, scaler, pred_lens, n_covariate_cols)
        
        elif task_type == 'anomaly_detection':
            out, eval_res = tasks.eval_anomaly_detection(model, all_train_data, all_train_labels, all_train_timestamps, all_test_data, all_test_labels, all_test_timestamps, delay)
        
        elif task_type == 'anomaly_detection_coldstart':
            out, eval_res = tasks.eval_anomaly_detection_coldstart(model, all_train_data, all_train_labels, all_train_timestamps, all_test_data, all_test_labels, all_test_timestamps, delay)
        
        else:
            assert False
        
        # Сохраняем исходные результаты TS2Vec
        pkl_save(f'{run_dir}/out.pkl', out)
        pkl_save(f'{run_dir}/eval_res.pkl', eval_res)
        
        print('\nEvaluation result:', {
            k: eval_res[k]
            for k in ('acc', 'auprc')
            if k in eval_res
        })
    
    print('\nFinished.')

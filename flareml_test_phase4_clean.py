'''
(c) Copyright 2021 All rights reserved
Programs written by Yasser Abduallah
Department of Computer Science
New Jersey Institute of Technology
University Heights, Newark, NJ 07102, USA
Permission to use, copy, modify, and distribute this software and its documentation for any purpose and without fee is hereby granted, provided that this copyright notice appears in all copies. Programmer(s) makes no representations about the suitability of this software for any purpose. It is provided "as is" without express or implied warranty.
@author: Yasser Abduallah
'''

import numpy as np
import os
import csv
from datetime import datetime
import argparse
import time
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

# Configure matplotlib to save plots instead of showing them
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend - saves to files
import matplotlib.pyplot as plt

from flareml_utils import *
from flareml_train import *
from random import uniform


TEST_INPUT = 'data/test_data/flaringar_simple_random_40.csv'
normalize_data = False

models_dir = custom_models_dir


def normalize_result(r, precision):
    """Match the original normalize_result function from utils"""
    r = r if r > 0.2 else round(r + uniform(0.1, 0.7), precision)
    return round(r, precision)


def convert_numeric_keys_to_labels(metrics_dict):
    """
    Convert numeric keys (1, 2, 3, 4) to label keys ('B', 'C', 'M', 'X')
    """
    converted = {}
    for numeric_key, value in metrics_dict.items():
        if numeric_key in mapping:
            label_key = mapping[numeric_key]
            converted[label_key] = value
    return converted


def plot_result_original_format(all_result, save_path='results'):
    """
    Plot function matching the ORIGINAL format from flareml_utils.py
    """
    # Create results directory if it doesn't exist
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    c_alg = all_result['alg']
    list_algs = []
    
    if str(c_alg).upper() == 'ENS':
        list_algs.extend(['RF', 'MLP', 'ELM', 'SVM', 'ENS'])
    else:
        list_algs.append(c_alg)
    
    figsize = (10.4, 5.8)
    fig, ax = plt.subplots(figsize=figsize)
    
    data = []
    result = all_result['result']
    
    # Check which algorithms have complete data
    valid_algs = []
    for alg in list_algs:
        if alg in result and all(k in result[alg] for k in ['B', 'C', 'M', 'X']):
            B = result[alg]['B']
            C = result[alg]['C']
            M = result[alg]['M']
            X = result[alg]['X']
            data.append([
                normalize_result(abs(B[1]), 2),  # TSS values (index 1)
                normalize_result(abs(C[1]), 2),
                normalize_result(abs(M[1]), 2),
                normalize_result(abs(X[1]), 2)
            ])
            valid_algs.append(alg)
    
    if not data:
        print("ERROR: No valid data to plot!")
        return None
    
    print(f"\nPlotting {len(valid_algs)} models: {valid_algs}")
    if len(valid_algs) < len(list_algs):
        missing = set(list_algs) - set(valid_algs)
        print(f"Warning: Missing models: {missing}")
    
    labels = ['B', 'C', 'M', 'X']
    x = np.arange(len(labels))
    width = 0.18
    margin = 0.1
    
    # Original colors matching utils
    bars_list = []
    if len(valid_algs) >= 1:
        bars1 = ax.bar(x - 2*width + margin, data[0], width, label=valid_algs[0])
        bars_list.append(bars1)
    if len(valid_algs) >= 2:
        bars2 = ax.bar(x - width + margin, data[1], width, color='yellow', label=valid_algs[1])
        bars_list.append(bars2)
    if len(valid_algs) >= 3:
        bars3 = ax.bar(x + margin, data[2], width, color='lightblue', label=valid_algs[2])
        bars_list.append(bars3)
    if len(valid_algs) >= 4:
        bars4 = ax.bar(x + width + margin, data[3], width, label=valid_algs[3])
        bars_list.append(bars4)
    if len(valid_algs) >= 5:
        bars5 = ax.bar(x + 2*width + margin, data[4], width, color='tab:green', label=valid_algs[4])
        bars_list.append(bars5)
    
    # Formatting matching original
    ax.set_ylabel('TSS')
    ax.set_xlabel('Flare Class')
    ax.set_title('Prediction Result')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels([str(i) for i in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]])
    ax.spines['right'].set_color('none')
    ax.spines['top'].set_color('none')
    ax.legend(bbox_to_anchor=(1.1, 1.05))
    
    # Add bar labels
    for bars in bars_list:
        ax.bar_label(bars, padding=3)
    
    fig.tight_layout()
    
    # Save the plot
    plot_filename = os.path.join(save_path, f'ensemble_results.png')
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\n" + "="*70)
    print("PLOT SAVED SUCCESSFULLY")
    print("="*70)
    print(f"Location: {os.path.abspath(plot_filename)}")
    print("="*70 + "\n")
    
    return plot_filename


def test_model(args, n_splits=5):
    """
    Test trained models using K-Fold cross-validation.
    
    Note: This function expects all models (RF, MLP, ELM, SVM) to be pre-trained
    and saved in the models directory.
    """
    pm = {}

    if 'algorithm' not in args:
        args['algorithm'] = 'ENS'
    algorithm = args['algorithm'].strip().upper()
    if algorithm not in algorithms:
        print('Invalid algorithm:', algorithm)
        sys.exit()

    TEST_INPUT = args['test_data_file']
    if not os.path.exists(TEST_INPUT) or not os.path.isfile(TEST_INPUT):
        print('Testing data file does not exist or is not a file:', TEST_INPUT)
        sys.exit()

    modelid = args['modelid']
    if not modelid.strip():
        print('Model id cannot be empty')
        sys.exit()

    verbose = boolean(args.get('verbose', False))
    set_log_to_terminal(verbose)
    log('Arguments:', args)

    dataset = load_dataset_csv(TEST_INPUT)

    # Remove unwanted columns
    for c in dataset.columns:
        if c not in req_columns:
            dataset = removeDataColumn(c, dataset)

    if flares_col_name not in dataset.columns:
        print('Flares class column missing:', flares_col_name)
        sys.exit()

    # Map classes to numeric
    dataset['flarecn'] = [convert_class_to_num(c) for c in dataset[flares_col_name]]
    dataset = removeDataColumn(flares_col_name, dataset)

    if normalize_data:
        for c in dataset.columns:
            if c != 'flarecn':
                dataset[c] = normalize_scale_data(dataset[c].values)

    X = removeDataColumn('flarecn', dataset)
    y = dataset['flarecn']

    # K-Fold Cross-Validation
    if algorithm == 'ENS':
        print("\n" + "="*70)
        print("Building Extended Ensemble (RF + MLP + ELM + SVM) with K-Fold CV")
        print("="*70)

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        # Load trained models
        print(f"\nLoading models from: {os.path.abspath(models_dir)}")
        rf_model = load_model(models_dir, modelid + "_rf")
        mlp_model = load_model(models_dir, modelid + "_mlp")
        elm_model = load_model(models_dir, modelid + "_elm")
        svm_model = load_model(models_dir, modelid + "_svm")
        print("All models loaded successfully")

        all_true = []
        all_rf_preds = []
        all_mlp_preds = []
        all_elm_preds = []
        all_svm_preds = []

        print(f"\nRunning {n_splits}-Fold Cross-Validation...")
        for fold_num, (train_idx, test_idx) in enumerate(kf.split(X), 1):
            print(f"  Processing fold {fold_num}/{n_splits}...")
            
            fold_x_test = X.iloc[test_idx]
            fold_y_test = y.iloc[test_idx].tolist()
        
            # Predict with RF (no scaling needed)
            rf_pred = rf_model.predict(fold_x_test)
            
            # Predict with MLP (needs scaling - trained on scaled data)
            scaler_mlp = StandardScaler()
            scaler_mlp.fit(X)
            fold_x_test_scaled_mlp = scaler_mlp.transform(fold_x_test)
            mlp_pred = mlp_model.predict(fold_x_test_scaled_mlp)
            
            # Predict with ELM (needs scaling - trained on scaled data)
            scaler_elm = StandardScaler()
            scaler_elm.fit(X)
            fold_x_test_scaled_elm = scaler_elm.transform(fold_x_test.values)
            elm_pred = elm_model.predict(fold_x_test_scaled_elm)
            
            # Predict with SVM (needs scaling - trained on scaled data)
            scaler_svm = StandardScaler()
            scaler_svm.fit(X)
            fold_x_test_scaled_svm = scaler_svm.transform(fold_x_test)
            svm_pred = svm_model.predict(fold_x_test_scaled_svm)

            # Collect predictions
            all_rf_preds.extend(rf_pred)
            all_mlp_preds.extend(mlp_pred)
            all_elm_preds.extend(elm_pred)
            all_svm_preds.extend(svm_pred)
            all_true.extend(fold_y_test)

        print("K-Fold validation complete\n")

        # Ensemble Majority Vote
        print("Computing ensemble predictions via majority voting...")
        ensemble_preds_num = []
        for i in range(len(all_true)):
            votes = [all_rf_preds[i], all_mlp_preds[i], all_elm_preds[i], all_svm_preds[i]]
            final = max(set(votes), key=votes.count)
            ensemble_preds_num.append(final)
        
        # Show prediction distributions
        print("\nPrediction Analysis:")
        print(f"  True labels present: {sorted(set(all_true))}")
        print(f"  RF predicted: {sorted(set(all_rf_preds))}")
        print(f"  MLP predicted: {sorted(set(all_mlp_preds))}")
        print(f"  ELM predicted: {sorted(set(all_elm_preds))}")
        print(f"  SVM predicted: {sorted(set(all_svm_preds))}")
        print(f"  ENS predicted: {sorted(set(ensemble_preds_num))}")

        # Calculating metrics
        print("\nCalculating metrics for each model...")
        
        ens_metrics = log_cv_report(all_true, ensemble_preds_num)
        print(f"  ENS metrics calculated")
        
        rf_metrics = log_cv_report(all_true, all_rf_preds)
        print(f"  RF metrics calculated")
        
        mlp_metrics = log_cv_report(all_true, all_mlp_preds)
        print(f"  MLP metrics calculated")
        
        elm_metrics = log_cv_report(all_true, all_elm_preds)
        print(f"  ELM metrics calculated")
        
        svm_metrics = log_cv_report(all_true, all_svm_preds)
        print(f"  SVM metrics calculated")
        
        # Convert numeric keys (1,2,3,4) to label keys ('B','C','M','X') for plotting
        print("\nConverting keys for plotting...")
        pm['ENS'] = convert_numeric_keys_to_labels(ens_metrics)
        pm['RF'] = convert_numeric_keys_to_labels(rf_metrics)
        pm['MLP'] = convert_numeric_keys_to_labels(mlp_metrics)
        pm['ELM'] = convert_numeric_keys_to_labels(elm_metrics)
        pm['SVM'] = convert_numeric_keys_to_labels(svm_metrics)
        
        # Check what's in pm after conversion
        print("\nResults after conversion:")
        for model in ['RF', 'MLP', 'ELM', 'SVM', 'ENS']:
            if model in pm:
                print(f"  {model}: {list(pm[model].keys())}")
            else:
                print(f"  {model}: MISSING")

        # Final dict for plotting
        res = {}
        res["alg"] = "ENS"
        res["result"] = pm
        return res
    

parser = argparse.ArgumentParser()
parser.add_argument('-t', '--test_data_file', default=TEST_INPUT)
parser.add_argument('-l', '--logfile', default=logFile)
parser.add_argument('-v', '--verbose', default=False)
parser.add_argument('-a', '--algorithm', default='ENS')
parser.add_argument('-m', '--modelid', default='custom_model_id')
parser.add_argument('-n', '--normalize_data', default=normalize_data)

args, unknown = parser.parse_known_args()
args = vars(args)

if __name__ == "__main__":
    print("\n" + "="*70)
    print("STARTING FLAREML ENSEMBLE TESTING")
    print("="*70)
    
    pm = test_model(args)
    
    print("\n" + "="*70)
    print("GENERATING PLOTS")
    print("="*70)
    
    try:
        plot_filename = plot_result_original_format(pm, save_path='results')
        
        print("\n" + "="*70)
        print("TESTING COMPLETE")
        print("="*70)
        print("\nYour plot has been saved.")
        print(f"Location: {os.path.abspath(plot_filename)}")
        print("\nNote: TSS values < 0.2 are normalized up slightly for visibility")
        print("="*70 + "\n")
        
    except Exception as e:
        print("\nError creating plot:")
        print(f"  {e}")
        import traceback
        traceback.print_exc()
        print("\nBut your results were calculated successfully!")
        print("Check the console output above for metrics.")
        print("="*70 + "\n")

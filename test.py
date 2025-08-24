import pandas as pd
import argparse
import ast
from functools import reduce

"""
================================================================================
Prediction Analysis Script
================================================================================
This script analyzes the output from the prediction generation script by comparing
the predicted GO terms against the ground-truth labels from the original datasets.
It calculates and reports precision, recall, F1-score, and sample-wise accuracy
(Jaccard Index) for each GO category and for the system as a whole.

Instructions:
1.  Ensure this script is in the same directory as your datasets and the prediction file.
2.  Run from the command line, providing the paths to the required files.

Example:
python analyze_results.py \
    --predictions_file full_predictions_bp_set.csv \
    --bp_truth biological_process_dataset.csv \
    --mf_truth molecular_function_dataset.csv \
    --cc_truth cellular_component_dataset.csv
================================================================================
"""

def safe_literal_eval(val):
    """
    Safely evaluates a string that looks like a list.
    Returns an empty list if the string is malformed or not a string.
    """
    if isinstance(val, str):
        try:
            return ast.literal_eval(val)
        except (ValueError, SyntaxError):
            return []
    return []

def load_and_merge_data(pred_path, bp_path, mf_path, cc_path):
    """
    Loads prediction and ground truth files, merges them into a single
    DataFrame for easy analysis.
    """
    print("Step 1: Loading and preparing data...")

    # Load predictions and convert string-lists to actual sets for comparison
    df_pred = pd.read_csv(pred_path)
    for col in ['Predicted_BP_GOs', 'Predicted_MF_GOs', 'Predicted_CC_GOs']:
        df_pred[col] = df_pred[col].apply(lambda x: set(safe_literal_eval(x)))
    
    # Load ground truth files
    df_truth_bp = pd.read_csv(bp_path)[['Sequence', 'GO_list']].rename(columns={'GO_list': 'True_BP_GOs'})
    df_truth_mf = pd.read_csv(mf_path)[['Sequence', 'GO_list']].rename(columns={'GO_list': 'True_MF_GOs'})
    df_truth_cc = pd.read_csv(cc_path)[['Sequence', 'GO_list']].rename(columns={'GO_list': 'True_CC_GOs'})
    
    # Convert ground truth string-lists to sets
    for df in [df_truth_bp, df_truth_mf, df_truth_cc]:
        col_name = [col for col in df.columns if 'True_' in col][0]
        df[col_name] = df[col_name].apply(lambda x: set(safe_literal_eval(x)))

    # Merge all dataframes into one, starting with the prediction file
    data_frames = [df_pred, df_truth_bp, df_truth_mf, df_truth_cc]
    # Use a left merge to ensure all predicted sequences are kept for analysis
    merged_df = reduce(lambda left, right: pd.merge(left, right, on='Sequence', how='left'), data_frames)

    # Clean up any NaN values that might result from the merge
    # by replacing them with empty sets
    for col in ['True_BP_GOs', 'True_MF_GOs', 'True_CC_GOs']:
         merged_df[col] = merged_df[col].apply(lambda x: x if isinstance(x, set) else set())

    print(f"Data loaded and merged for {len(merged_df)} sequences.")
    return merged_df


def calculate_and_print_metrics(df):
    """
    Calculates TP, FP, FN, Precision, Recall, F1-score, and sample-wise
    accuracy, then prints comprehensive reports.
    """
    print("\nStep 2: Analyzing predictions and calculating metrics...")

    # Dictionary to store counts for each category
    results = {
        'BP': {'TP': 0, 'FP': 0, 'FN': 0, 'jaccard_sum': 0},
        'MF': {'TP': 0, 'FP': 0, 'FN': 0, 'jaccard_sum': 0},
        'CC': {'TP': 0, 'FP': 0, 'FN': 0, 'jaccard_sum': 0},
        'System-Wide': {'TP': 0, 'FP': 0, 'FN': 0, 'jaccard_sum': 0}
    }

    num_samples = len(df)
    if num_samples == 0:
        print("No data to analyze.")
        return

    # Iterate through each row (each protein) to calculate counts
    for _, row in df.iterrows():
        # --- Category-specific calculations ---
        for category in ['BP', 'MF', 'CC']:
            true_set = row[f'True_{category}_GOs']
            pred_set = row[f'Predicted_{category}_GOs']
            
            intersection = true_set.intersection(pred_set)
            union = true_set.union(pred_set)

            tp = len(intersection)
            fp = len(pred_set.difference(true_set))
            fn = len(true_set.difference(pred_set))
            
            # Calculate Jaccard Index for the sample
            jaccard = tp / len(union) if len(union) > 0 else 1.0 # Perfect score if both sets are empty

            # Add to category-specific counts
            results[category]['TP'] += tp
            results[category]['FP'] += fp
            results[category]['FN'] += fn
            results[category]['jaccard_sum'] += jaccard

        # --- System-wide calculations for the row ---
        all_true = row['True_BP_GOs'].union(row['True_MF_GOs'], row['True_CC_GOs'])
        all_pred = row['Predicted_BP_GOs'].union(row['Predicted_MF_GOs'], row['Predicted_CC_GOs'])

        total_intersection = all_true.intersection(all_pred)
        total_union = all_true.union(all_pred)

        total_tp = len(total_intersection)
        total_fp = len(all_pred.difference(all_true))
        total_fn = len(all_true.difference(all_pred))
        total_jaccard = total_tp / len(total_union) if len(total_union) > 0 else 1.0

        # Add to overall system counts
        results['System-Wide']['TP'] += total_tp
        results['System-Wide']['FP'] += total_fp
        results['System-Wide']['FN'] += total_fn
        results['System-Wide']['jaccard_sum'] += total_jaccard


    # --- Print the final reports ---
    print("\n" + "="*70)
    print("                    PERFORMANCE ANALYSIS REPORT")
    print("="*70)
    print(f"{'Category':<15} | {'True Positives':<15} | {'False Positives':<16} | {'False Negatives':<16}")
    print("-"*70)

    for category, counts in results.items():
        if category != 'System-Wide':
            print(f"{category:<15} | {counts['TP']:<15} | {counts['FP']:<16} | {counts['FN']:<16}")

    print("-"*70)
    total_counts = results['System-Wide']
    print(f"{'System-Wide':<15} | {total_counts['TP']:<15} | {total_counts['FP']:<16} | {total_counts['FN']:<16}")
    print("="*70)

    print("\n" + "="*60)
    print("                      METRICS REPORT")
    print("="*60)
    print(f"{'Category':<15} | {'Precision':<12} | {'Recall':<12} | {'F1-Score':<12}")
    print("-"*60)

    for category, counts in results.items():
        tp, fp, fn = counts['TP'], counts['FP'], counts['FN']
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        if category == 'System-Wide':
            print("-"*60)
        
        print(f"{category:<15} | {precision:<12.4f} | {recall:<12.4f} | {f1_score:<12.4f}")

    print("="*60)

    print("\n" + "="*60)
    print("               SAMPLE-WISE ACCURACY REPORT (Jaccard)")
    print("="*60)
    print(f"{'Category':<15} | {'Avg. Accuracy':<15}")
    print("-"*60)
    for category, counts in results.items():
        avg_accuracy = counts['jaccard_sum'] / num_samples
        if category == 'System-Wide':
            print("-"*60)
        print(f"{category:<15} | {avg_accuracy:<15.4f}")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Analyze the performance of GO term predictions against a ground truth.")
    parser.add_argument("--predictions_file", type=str, required=True, help="Path to the CSV file containing model predictions.")
    parser.add_argument("--bp_truth", type=str, required=True, help="Path to the ground-truth CSV for Biological Process.")
    parser.add_argument("--mf_truth", type=str, required=True, help="Path to the ground-truth CSV for Molecular Function.")
    parser.add_argument("--cc_truth", type=str, required=True, help="Path to the ground-truth CSV for Cellular Component.")
    args = parser.parse_args()

    # Load and merge data
    analysis_df = load_and_merge_data(
        args.predictions_file,
        args.bp_truth,
        args.mf_truth,
        args.cc_truth
    )

    # Calculate and display the final metrics
    calculate_and_print_metrics(analysis_df)


if __name__ == '__main__':
    main()

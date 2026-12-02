from eda import load_data, run_eda, group_cancer_data
from sklearn.model_selection import train_test_split
from preProcessing import clean_data, featureSelection
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report
from visualization import plot_nb_tuning, plot_dt_tuning
import pandas as pd

def prepare_data():
    data, targets, genes = load_data()

    run_eda(data, targets, genes)

    cancer_data = group_cancer_data(genes, targets)

    training_data = {}
    validation_data = {}
    test_data = {}

    # Loop through each cancer type and separate the genes and targets.
    for cancer_type, cancer_info in cancer_data.items():
        genes = cancer_info["genes"]
        targets = cancer_info["targets"]

        # Split the genes and targets into training and test data within the cancer type. 60/40 split
        x_train, x_temp, y_train, y_temp = train_test_split(genes, targets, train_size = 0.60, random_state = 42)

        # Split the temp sets into equal parts for the validation and test sets. Now with training data there is a 60/20/20 split.
        x_val, x_test, y_val, y_test = train_test_split(x_temp, y_temp, train_size = 0.50, random_state = 42)

        # Assign the split data to the corresponding dictionaries.
        training_data[cancer_type] = {"genes": x_train, "targets": y_train}
        validation_data[cancer_type] = {"genes": x_val, "targets": y_val}
        test_data[cancer_type] = {"genes": x_test, "targets": y_test}

    for cancer_type in training_data:
        print(cancer_type)
        print("Training:", len(training_data[cancer_type]["genes"]))
        print("Validation:", len(validation_data[cancer_type]["genes"]))
        print("Testing:", len(test_data[cancer_type]["genes"]))

    # ---------- Consolidate the split data ---------
    x_train = pd.concat([cancer_info["genes"] for cancer_info in training_data.values()])
    y_train = pd.concat([cancer_info["targets"] for cancer_info in training_data.values()])

    x_val = pd.concat([cancer_info["genes"] for cancer_info in validation_data.values()])
    y_val = pd.concat([cancer_info["targets"] for cancer_info in validation_data.values()])

    x_test = pd.concat([cancer_info["genes"] for cancer_info in test_data.values()])
    y_test = pd.concat([cancer_info["targets"] for cancer_info in test_data.values()])

    print("\nShape of data before pre-processing:")
    print("Training: ", x_train.shape)
    print("Validation: ", x_val.shape)
    print("Test: ", x_test.shape)

    # --------- Begin of data transformation ---------

    # Remove the genes that were not selected from validation and test sets.
    x_train, selected_genes, scaler = clean_data(x_train)

    x_val = x_val.loc[:, selected_genes]
    x_test = x_test.loc[:, selected_genes]

    # Save original row indices
    val_indices = x_val.index
    test_indices = x_test.index

    # Apply standardization to each gene of both the validation and test data sets.
    x_val = scaler.transform(x_val)
    x_test = scaler.transform(x_test)

    # Convert both validation and test sets back into pandas data frames.
    x_val = pd.DataFrame(x_val, columns = selected_genes, index = val_indices)
    x_test = pd.DataFrame(x_test, columns = selected_genes, index = test_indices)

    # Check the mean and standard deviation of the training data.
    print("\nMean and standard deviation:")
    print("Mean: ", x_train.mean().mean())
    print("Std: ", x_train.std(ddof = 0).mean())

    return x_train, y_train, x_val, y_val, x_test, y_test


def train_bayes_model(x_train, y_train, x_val, y_val):

    # ---------- Gaussian Naive Bayes Model Experiments---------
    print("\n---------- Gaussian Naive Bayes Model Tuning ----------")

    print("\nTesting different feature counts represented by k:")

    k_values = [50, 100, 250, 500]  # Different K values that will be used for the optimal feature size of samples.

    k_results = {}

    # ---------- Experiment 1: Feature selection size ----------
    # Testing which feature selection size is optimal for Bayes model.
    for k in k_values:
        # Select the top k genes using the training data.
        x_train_selected, selector = featureSelection(x_train, y_train, k)

        # Apply the same selected genes to the validation data.
        x_val_selected = selector.transform(x_val)

        # Retrieve the selected gene names.
        selected_genes = selector.get_feature_names_out()

        # Convert validation data back into a data frame.
        x_val_selected = pd.DataFrame(x_val_selected, columns=selected_genes, index = x_val.index)

        # Create and train Gaussian Naive Bayes model.
        model = GaussianNB()
        model.fit(x_train_selected, y_train)

        # Predict the validation labels.
        y_pred = model.predict(x_val_selected)

        # Calculate the macro F1-score.
        score = f1_score(y_val, y_pred, average = "macro")

        k_results[k] = score

        print(f"\nk = {k}")
        print(f"Validation Macro F1-score: {score:.4f}")

    best_k = max(k_results, key = k_results.get)

    print("\nBest value of k:", best_k)
    print("Best validation F1-score:", k_results[best_k])

    # ---------- Experiment 2: Tune var_smoothing ----------

    # Select genes using best k value
    x_train_selected, selector = featureSelection(x_train, y_train, best_k)

    # Apply selection to validation data
    x_val_selected = selector.transform(x_val)

    selected_genes = selector.get_feature_names_out()

    x_val_selected = pd.DataFrame(x_val_selected, columns = selected_genes, index = x_val.index)

    # Values of var_smoothing
    smoothing_values = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]

    smoothing_results = {}

    best_score = -1
    best_smoothing = None
    best_model = None

    print("\nTesting different var smoothing values:")

    for smoothing in smoothing_values:
        # Create Gaussian Naive Bayes with the current smoothing value.
        model = GaussianNB(var_smoothing = smoothing)

        # Train the model.
        model.fit(x_train_selected, y_train)

        # Predict validation labels.
        y_pred = model.predict(x_val_selected)

        # Calculate Macro F1-score.
        score = f1_score(y_val, y_pred, average = "macro")

        smoothing_results[smoothing] = score

        print(f"\nVar smoothing: {smoothing}")
        print(f"Validation Macro F1-score: {score:.10f}")

        if score > best_score:
            best_score = score
            best_smoothing = smoothing
            best_model = model

    print("\nBest Gaussian Naive Bayes configuration:")
    print("Number of genes:", best_k)
    print("Var smoothing:", best_smoothing)
    print("Validation Macro F1-score:", best_score)

    # Display both Gaussian Naive Bayes tuning experiments.
    plot_nb_tuning(list(k_results.keys()), list(k_results.values()), list(smoothing_results.keys()), list(smoothing_results.values()))

    # Train the final Gaussian Naive Bayes model.
    x_train_selected, selector = featureSelection(x_train, y_train, best_k)

    # var_smoothing had no meaningful improvement, so the default value is used.
    best_bayes_model = GaussianNB(var_smoothing = 1e-9)
    best_bayes_model.fit(x_train_selected, y_train)

    # Evaluate the final model.
    x_val_selected = selector.transform(x_val)

    selected_genes = selector.get_feature_names_out()

    x_val_selected = pd.DataFrame(x_val_selected, columns = selected_genes, index = x_val.index)

    y_pred = best_bayes_model.predict(x_val_selected)
    best_score = f1_score(y_val, y_pred, average = "macro")

    print("\nVar_Smoothing had no meaningful improvement therefor the default value was retained.")

    print("\nFinal Gaussian Naive Bayes Model (Validation Set):")
    print("Number of genes:", best_k)
    print("Var smoothing:", best_bayes_model.var_smoothing)
    print(f"Validation Macro F1-score: {best_score:.10f}")

    return best_bayes_model, selector, best_k, best_score

def train_tree_model(x_train, y_train, x_val, y_val):
    print("\n---------- Decission Tree Tuning ----------")
    print("\nTesting diffent values for max_depth and samples_split")
    print()

    # Max depth and minimum samples required to split a node.
    depth_values = [1, 2, 3, 5, None]
    split_values = [2, 5, 10, 20]

    # Setting a default best tree.
    best_tree_score = -1
    best_tree_model = None
    best_depth = None
    best_split = None

    # Store the results of all 20 combinations.
    dt_results = {}

    # Tuning hyperparameters.
    for depth in depth_values:
        for split in split_values:
            tree_model = DecisionTreeClassifier(max_depth = depth, min_samples_split = split, random_state = 42)

            tree_model.fit(x_train, y_train) # Fit the tree with the data and labels.
            y_pred = tree_model.predict(x_val)

            tree_score = f1_score(y_val, y_pred, average = 'macro')

            # Save the score for visualization.
            dt_results[(depth, split)] = tree_score

            print(
                f"max_depth={depth}, "
                f"min_samples_split={split}, "
                f"Macro F1={tree_score:.10f}"
            )

            # If current hyperparameters are better than the default best make them the new best parameters.
            if tree_score > best_tree_score:
                best_tree_score = tree_score
                best_tree_model = tree_model
                best_depth = depth
                best_split = split

    # Display both Decision Tree tuning experiments.
    plot_dt_tuning(depth_values, split_values, dt_results)

    print("\nBest Decision Tree Configuration (Validation Set):")
    print(f"max_depth: {best_depth}")
    print(f"min_samples_split: {best_split}")
    print(f"Validation Macro F1-score: {best_tree_score:.10f}")

    return best_tree_model, best_tree_score, best_depth, best_split



def main():

    # Prepare the dataset.
    x_train, y_train, x_val, y_val, x_test, y_test = prepare_data()

    # Train Gaussian Naive Bayes.
    best_bayes_model, selector, best_k, bayes_score = train_bayes_model(x_train, y_train, x_val, y_val)

    # Apply the same feature selection to validation data.
    x_train_selected = selector.transform(x_train)
    x_val_selected = selector.transform(x_val)

    selected_genes = selector.get_feature_names_out()

    # Convert selected data back into pandas Data Frames.
    x_train_selected = pd.DataFrame(x_train_selected, columns = selected_genes, index = x_train.index)
    x_val_selected = pd.DataFrame(x_val_selected, columns = selected_genes, index = x_val.index)

    # Train Decision Tree.
    best_tree_model, tree_score, best_depth, best_split = train_tree_model(x_train_selected, y_train, x_val_selected, y_val)

    # Compare the two models with the validation data.
    print("\nValidation Model Comparison:")
    print(f"Gaussian Naive Bayes: {bayes_score:.10f}")
    print(f"Decision Tree: {tree_score:.10f}")

    # Apply feature selection to test data.
    x_test_selected = selector.transform(x_test)

    # Convert test data back into Data Frame.
    x_test_selected = pd.DataFrame(x_test_selected, columns = selected_genes, index = x_test.index)

    # Gaussian Bayes evaluation with test data.
    bayes_predictions = best_bayes_model.predict(x_test_selected)
    bayes_test_f1 = f1_score(y_test, bayes_predictions, average = 'macro')
    bayes_test_accuracy = accuracy_score(y_test, bayes_predictions)

    # Decision Tree evaluation with test data.
    tree_predictions = best_tree_model.predict(x_test_selected)
    tree_test_f1 = f1_score(y_test, tree_predictions, average = 'macro')
    tree_test_accuracy = accuracy_score(y_test, tree_predictions)

    # Final Test Results
    print("\n---------- Final Test Results (Test Set) ----------")

    print("\nGaussian Naive Bayes:")
    print(f"Macro F1-score: {bayes_test_f1:.10f}")
    print(f"Accuracy: {bayes_test_accuracy:.10f}")

    print("\nDecision Tree:")
    print(f"Macro F1-score: {tree_test_f1:.10f}")
    print(f"Accuracy: {tree_test_accuracy:.10f}")

    # Classification Reports
    print("\nGaussian Naive Bayes Classification Report:")
    print(classification_report(y_test, bayes_predictions, digits=4))

    print("\nDecision Tree Classification Report:")
    print(classification_report(y_test, tree_predictions, digits=4))

main()

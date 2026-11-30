import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif, SelectKBest

# Cleans the data of any genes with 0 standard deviation determined by the training set.
def clean_data(x_train):
    # Remove any genes that have a standard deviation of 0 from the training set.
    x_train = x_train.loc[:, x_train.std() != 0]

    # Find the genes that have a standard deviation.
    selected_genes = x_train.columns

    # Check for missing values in the training data.
    missing_values = x_train.isnull().sum().sum()

    print("\nMissing values in training data.")
    print(missing_values)

    # Check for infinite values in the training data.
    infiniteValues = np.isinf(x_train).sum().sum()

    print("\nInfinite values in the training data.")
    print(infiniteValues)

    train_indices = x_train.index # Save original row indicies.

    # Standardization of training data.
    scaler = StandardScaler()
    scaler.fit(x_train) # Find the mean and standard deviation of every gene.
    x_train = scaler.transform(x_train) # Applies standardization to every gene.

    # Convert numpy array back into pandas dataframe.
    x_train = pd.DataFrame(x_train, columns = selected_genes, index = train_indices)

    return x_train, selected_genes, scaler

def featureSelection(x_train, y_train, k):
    # Save original row indices.
    train_indices = x_train.index

    # Create the feature selector
    selector = SelectKBest(score_func = f_classif, k = k)

    # fit selector using training data and select the top genes represented with k.
    x_train = selector.fit_transform(x_train, y_train)

    # Retrieve the names of the selected genes.
    selected_genes = selector.get_feature_names_out()

    # Convert the selected genes back into a dataframe.
    x_train = pd.DataFrame(x_train, columns = selected_genes, index = train_indices)

    return x_train, selector
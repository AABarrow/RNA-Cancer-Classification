import pandas as pd
import matplotlib.pyplot as plt

# Load the data, targets, and genes into different variables for later use.
def load_data():

    data = pd.read_csv("Data/TCGA-PANCAN-HiSeq-801x20531/data.csv")
    targets = pd.read_csv("Data/TCGA-PANCAN-HiSeq-801x20531/labels.csv")

    genes = data.iloc[:, 1:]

    return data, targets, genes

# Runs different calculations on the gene data as total population.
def run_eda(data, targets, genes):
    # Prints the dimensions of the data.
    print("Dimensions of Data:")
    print(data.shape)
    print(targets.shape)
    print()

    # Tests if the data and targets files are matched up properly.
    print("Does the Data match the Targets:")
    print(data["Unnamed: 0"].equals(targets["Unnamed: 0"]))
    print()

    # Prints how many of the samples are of which cancer type.
    print("Amount of cancer types:")
    print(targets["Class"].value_counts())
    print()

    # Prints missing expressions.
    print("Missing expressions:")
    print(data.isnull().sum().sum())
    print(targets.isnull().sum().sum())
    print()

    # Prints duplicates.
    print("Duplicate Identifiers:")
    print(data["Unnamed: 0"].duplicated().sum())
    print(targets["Unnamed: 0"].duplicated().sum())
    print()

    # Prints information about the numerical measurements.
    print("Numerical Measurments:")
    print(data.describe())
    print()

    # Calculates the standard deviation of each gene.
    gene_std = genes.std()

    # Counts the genes with 0 standard deviation and removes them.
    noDeviation = (gene_std == 0).sum()
    print("Genes with 0 standard deviation:")
    print(noDeviation)
    print()

    # Prints 10 genes with the highest standard deviation.
    print("10 genes with the highest standard degiation:")
    print(gene_std.sort_values(ascending = False).head(10))
    print()

    # Mean and median of the data.
    gene_mean = genes.mean()
    gene_median = genes.median()

    print("Gene Mean:")
    print(gene_mean)
    print()
    print("Gene Median:")
    print(gene_median)
    print()

# Create a dictonary that holds each cancer class in data frames.
def group_cancer_data(genes, targets):
    cancer_data = {}

    for cancer_type in targets["Class"].unique():
        mask = targets["Class"] == cancer_type
        cancer_data[cancer_type] = {"genes": genes[mask], "targets": targets.loc[mask, "Class"]}

    return cancer_data

# Makes statistical calculations on the individual cancer classes.
def analyze_cancer_data(cancer_data):
    cancer_statistics = {}

    # loops through each cancer class and performs calculations on each gene in that cancer class.
    for cancer_type, gene_data in cancer_data.items():
        gene_data = gene_data["genes"]

        cancer_statistics[cancer_type] = {
            "std": gene_data.std(),
            "mean": gene_data.mean(),
            "median": gene_data.median(),
            "skew": gene_data.skew(),
            "kurtosis": gene_data.kurt()
        }

    return cancer_statistics

# Print function to visualize difference in cancer class statistics.
def print_cancer_statistics(cancer_statistics):
    for cancer_type, statistics in cancer_statistics.items():
        print(f"\n---------- {cancer_type} ----------")
        print("Standard Deviation:")
        print(statistics["std"])

        print("\nMean:")
        print(statistics["mean"])

        print("\nMedian:")
        print(statistics["median"])

        print("\nSkewness:")
        print(statistics["skew"])

        print("\nKurtosis:")
        print(statistics["kurtosis"])

def visualize_eda(targets, genes):
    cancer_counts = targets["Class"].value_counts() # Count how many samples belong to each cancer type.

    plt.figure(figsize = (8, 5)) # Create plotting area.
    plt.bar(cancer_counts.index, cancer_counts.values) # Create bar chart.

    # Build the labels of the chart.
    plt.title("Distribution of Cancer Types")
    plt.xlabel("Cancer Type")
    plt.ylabel("Number of Samples")

    plt.tight_layout() # Adjust spacing.
    plt.show()

    # Find a gene with differences between cancer types.
    cancer_types = targets["Class"].unique()

    # Calculate the average expressions of each gene for each cancer type.
    class_means = {}

    for cancer_type in cancer_types:
        mask = targets["Class"] == cancer_type
        class_means[cancer_type] = genes.loc[mask].mean()

    # Convert to data frame.
    class_means = pd.DataFrame(class_means)

    # Calculate the range between the highest and lowest class means.
    mean_range = class_means.max(axis = 1) - class_means.min(axis = 1)

    # Normalize each gene's standard deviation.
    gene_scores = mean_range / genes.std()

    # Find the gene with the highest score.
    selected_gene = gene_scores.idxmax()

    print("\nGene selected for expression visualization:")
    print(selected_gene)
    print("Class means:")
    print(class_means.loc[selected_gene])

    # gene expression by cancer type
    expression_data = []

    for cancer_type in cancer_types:
        mask = targets["Class"] == cancer_type
        expression_data.append(genes.loc[mask, selected_gene])

    plt.figure(figsize = (8, 5))

    plt.boxplot(expression_data, tick_labels = cancer_types)

    plt.title(f"Expression of {selected_gene} Across Cancer Types")
    plt.xlabel("Cancer Type")
    plt.ylabel("Gene Expression")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":

    data, targets, genes = load_data()

    # Updates the 
    run_eda(data, targets, genes)

    cancer_data = group_cancer_data(genes, targets)

    cancer_statistics = analyze_cancer_data(cancer_data)

    print_cancer_statistics(cancer_statistics)

    visualize_eda(targets, genes)
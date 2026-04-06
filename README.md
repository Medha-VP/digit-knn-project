# Digit Recognition with KNN

## Description
This project implements a K-Nearest Neighbors (KNN) classifier to recognize handwritten digits using the scikit-learn digits dataset.

## Dataset
- **Source**: scikit-learn's `load_digits()` dataset
- **Size**: 1,797 samples
- **Features**: 64 features (8x8 pixel grayscale images)
- **Classes**: 10 digits (0-9)

## Algorithm
- **Classifier**: K-Nearest Neighbors
- **Default k**: 3
- **Distance metric**: Minkowski (default)

## Results
- **Accuracy**: ~98.3% (with k=3)
- **Evaluation**: Confusion matrix and accuracy scores for different k values

## Output
The script generates the following visualizations (saved as PNG files):
- `predictions.png`: Sample predictions on test digits
- `k_vs_accuracy.png`: Accuracy vs. k-value plot
- `example_digit.png`: Example digit from the dataset

## Installation
1. Clone or download this repository
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
Run the script to train the model and generate results:
```bash
python knn_digit.py
```

The script will:
1. Load and split the dataset
2. Train a KNN classifier
3. Make predictions on test data
4. Display accuracy and confusion matrix
5. Generate and save visualization plots

## Dependencies
- numpy
- matplotlib
- scikit-learn
- pandas (listed in requirements but not used in code)

- ## My Understanding
In this project, I learned how KNN works by comparing a test digit with similar digits in the training dataset. The model does not explicitly learn patterns but classifies based on similarity using distance measures.

## Observations
- Accuracy is highest around k = 3 to 5
- Larger k values reduce noise but may reduce accuracy
- Some digits like 3 and 8 are sometimes misclassified due to similarity

## Applications
- Handwritten digit recognition (postal codes, bank cheques)
- OCR systems
- Document processing

# Five Machine Learning Interview Questions

Seohyun Hong

CDS 303 - Scientific Data Mining

Fall 2026

## Introduction

In CDS 303, I learned many different machine learning methods. I learned how they work and how to evaluate their results. One thing I found interesting was that a model with good accuracy is not always the best model.

In this post, I will answer five machine learning interview questions. I will use the concepts and examples from our lectures and textbook. I will also explain what I would do in each situation and why.

---

## Before Midterm Exam

### Question 1. Fraud Detection

Your model shows 95% accuracy on a fraud-detection dataset where only 2% of transactions are fraudulent. Is this a good model? How would you evaluate and improve it?

#### My Answer

At first, 95% accuracy may look like a good result. However, I do not think it is enough in this case. Only 2% of the transactions are fraudulent. This means that the dataset has a class imbalance problem. We learned a similar example in the lecture about imbalanced classes. (Tan et al., 2014, p. 295)[^1]

Let's say there are 1,000 transactions. Based on the question, 980 are normal and 20 are fraudulent. If a model predicts all transactions as normal, the results will be:

- Accuracy = 980 / 1,000 = 98%
- Recall = 0 / 20 = 0%

The accuracy is even higher than 95%. But the model does not find any fraud. So, I need more information before deciding whether the given model is good or not. (Tan et al., 2014, pp. 295–297)[^2]

I would first look at the confusion matrix. I would especially check false negatives and false positives. A false negative means missing a fraud case. A false positive means predicting a normal transaction as fraud.

I would use precision, recall, and the F1-score. Precision tells me how many predicted fraud cases are actually fraud. Recall tells me how many actual fraud cases the model finds. The F1-score considers both of them. (Tan et al., 2014, pp. 296–298)[^3]

For this problem, I would focus more on recall. Missing fraud could cause financial losses. But I would not ignore precision because too many false alarms could also cause problems. I would check the ROC curve to compare the true positive rate and false positive rate. (Tan et al., 2014, pp. 298–301)[^4]

For improvement, I would try oversampling or undersampling on the training data. Oversampling may repeat noisy data and cause overfitting. Undersampling may remove useful data. (Tan et al., 2014, pp. 305–306)[^5] I would also consider cost-sensitive learning if missing fraud is more costly than a false alarm. (Tan et al., 2014, pp. 302–304)[^6]

Finally, I would use validation data to compare the models. I would keep the original class distribution in a separate test set. (Tan et al., 2014, pp. 184, 186–187, 305)[^7] I want a model that actually finds fraud, not just a model with a high accuracy.

### Footnotes on Question 1

[^1]: Tan et al. (2014), Introduction to Data Mining, Chapter 5, Section 5.7, p. 295, Class Imbalance Problem. CDS 303, Week 3-3: Imbalanced Class Problem (`week3_2_imbalanced_classes.pdf`), Slides 3 and 7.

[^2]: Tan et al. (2014), pp. 295–297. CDS 303, Week 3-3: Imbalanced Class Problem (`week3_2_imbalanced_classes.pdf`), Slides 7 and 9. The calculation uses the percentages given in the question.

[^3]: Tan et al. (2014), Chapter 5, Section 5.7.1, pp. 296–298, Table 5.6 and Equations 5.74–5.76. CDS 303, Week 3-3: Imbalanced Class Problem (`week3_2_imbalanced_classes.pdf`), Slides 4–5 and 9–12.

[^4]: Tan et al. (2014), Chapter 5, Section 5.7.2, pp. 298–301, The Receiver Operating Characteristic Curve. CDS 303, Week 3-3: Imbalanced Class Problem (`week3_2_imbalanced_classes.pdf`), Slides 12 and 17–20.

[^5]: Tan et al. (2014), Chapter 5, Section 5.7.4, pp. 305–306, Sampling-Based Approaches. CDS 303, Week 3-3: Imbalanced Class Problem (`week3_2_imbalanced_classes.pdf`), Slide 22.

[^6]: Tan et al. (2014), Chapter 5, Section 5.7.3, pp. 302–304, Cost-Sensitive Learning. CDS 303, Week 3-3: Imbalanced Class Problem (`week3_2_imbalanced_classes.pdf`), Slide 21.

[^7]: Tan et al. (2014), Chapter 4, pp. 184, 186–187, Validation and Model Evaluation; Chapter 5, p. 305, Sampling-Based Approaches. CDS 303, Week 3-1: Model Overfitting (`week3_1_overfitting.pdf`), Slides 16–18; Week 3-3: Decision tree, Lab 2 (`week3_3_Lab2.pdf`), Slides 11–12.

### Question 2. Loan-Default Prediction

You need a model for loan-default prediction. Compare logistic regression, a decision tree, and a random forest — which would you choose and why?

#### My Answer

For loan-default prediction, I would consider both accuracy and how easy it is to understand the model. This is a classification problem because there are two possible outcomes: default or no default. (Tan et al., 2014, pp. 148, 153)[^8]

Logistic regression would be my first choice as a starting model. In Week 6, we learned that logistic regression uses a sigmoid function. It changes a weighted sum of input values into a value between 0 and 1. In this case, the output can represent the estimated probability of loan default. Its basic structure is simple. However, it may have difficulty finding complex patterns. (Week 6-1, Slide 3; Tan et al., 2014, pp. 251–252)[^9]

I also remember the loan-default example from our Week 2 lecture. The decision tree used home ownership, marital status, and annual income. In the example, all the home owners repaid their loans. I could follow each branch and understand how the prediction was made. This is a good point of a small decision tree. However, these classroom rules should not automatically be used for real loan decisions. (Tan et al., 2014, pp. 153–154, 169)[^10]

One problem with decision trees is overfitting. A large tree may have a low training error but a high test error. I would consider pruning to make the tree less complex. (Tan et al., 2014, pp. 174, 184–185)[^11]

Random forest uses multiple decision trees. It uses bootstrap samples and randomly selected features. Each tree makes a prediction, and the trees vote on the final class. This helps reduce variance. However, it is harder to explain and requires more computation. (Tan et al., 2014, pp. 292–293; Week 4-1, Slide 31)[^12]

One interesting result from Table 5.5 is that random forest had 74.5% accuracy on the German dataset, while a decision tree had 70.9%. However, both had 85.8% accuracy on the Credit dataset. So, random forest is not always better. (Tan et al., 2014, p. 294)[^13]

I would start with logistic regression and compare all three models using cross-validation. If default cases are rare, I would also check precision and recall. I would use separate test data for the final evaluation. (Tan et al., 2014, pp. 186–187, 295–297)[^14]

If random forest gives much better results, I would consider using it. Otherwise, I would prefer a simpler model because understanding loan decisions is also important.

### Footnotes on Question 2

[^8]: Tan et al. (2014), Introduction to Data Mining, Chapter 4, Section 4.2, p. 148; p. 153, Figure 4.6. CDS 303, Week 2-2: Classification – Basic Concepts and Techniques (`week2_2_basic_classification.pdf`), Slides 4–5 and 12.

[^9]: CDS 303, Week 6-1: Artificial Neural Networks (1) (`week6_1_ann(1).pdf`), Slide 3, Logistic regression. Tan et al. (2014), Chapter 5, Section 5.4.2, pp. 251–252, Figure 5.18, for the sigmoid function. The discussion of the basic logistic regression model is based on the lecture formula.

[^10]: Tan et al. (2014), Chapter 4, pp. 153–154, Figures 4.6–4.7; p. 169, Characteristics of Decision Tree Induction. CDS 303, Week 2-2: Classification – Basic Concepts and Techniques (`week2_2_basic_classification.pdf`), Slides 12–19 and 65.

[^11]: Tan et al. (2014), Chapter 4, Section 4.4, p. 174; Section 4.4.5, pp. 184–185. CDS 303, Week 3-1: Model Overfitting (`week3_1_overfitting.pdf`), Slides 6–10 and 25–29.

[^12]: Tan et al. (2014), Chapter 5, Section 5.6.6, pp. 292–293, Random Forests. CDS 303, Week 4-1: Ensemble Techniques (`week4_1_ensemble-1.pdf`), Slides 27–29 and 31.

[^13]: Tan et al. (2014), Chapter 5, Section 5.6.7, p. 294, Table 5.5, Empirical Comparison among Ensemble Methods.

[^14]: Tan et al. (2014), Chapter 4, Section 4.5, pp. 186–187; Chapter 5, pp. 295–297. CDS 303, Week 3-1: Model Overfitting (`week3_1_overfitting.pdf`), Slides 16–18; Week 3-3: Imbalanced Class Problem (`week3_2_imbalanced_classes.pdf`), Slides 7 and 9.

---

## After Midterm Exam

### Question 3. Choosing the Number of Clusters

How do you choose the number of clusters k, and how would you argue your clustering is good when there are no ground-truth labels?

#### My Answer

I think one difficult part of clustering is that we do not know the correct labels. In classification, we can compare predictions with actual class labels. But we cannot do this in the same way for clustering without ground-truth labels. So, I would use internal measures to evaluate the clusters. (Tan et al., 2014, p. 535)[^15]

Before using K-means, I would check the scales of the features. If they are very different, I would standardize them because K-means uses distances to assign points to clusters. (Tan et al., 2014, pp. 64–65, 497)[^16]

I would first run K-means with different values of k. Then, I would calculate the sum of squared errors (SSE) for each result. SSE is the sum of squared distances between data points and their own centroids. (Tan et al., 2014, p. 500)[^17]

In Week 13-2, we used four data points: 1, 2, 4, and 5.

When k = 1, the centroid is 3.

SSE = 4 + 1 + 1 + 4 = 10

When k = 2, the centroids are 1.5 and 4.5.

SSE = 0.25 + 0.25 + 0.25 + 0.25 = 1

The SSE becomes much smaller when we use two clusters. (Week 13-2, Slide 21; Tan et al., 2014, p. 537)[^18]

However, I would not choose k just because it has the lowest SSE. The best possible SSE generally decreases as k increases. I would use the elbow method to find where the improvement becomes much smaller. (Tan et al., 2014, pp. 546–547)[^17]

Another measure I would use is the silhouette coefficient. It considers cohesion and separation. I want points in the same cluster to be close and different clusters to be well separated. A silhouette value close to 1 is good. A negative value means that a point may fit better in another cluster. (Tan et al., 2014, pp. 535, 541–542)[^19]

In Example 8.13, both SSE and the average silhouette coefficient suggest 10 clusters. But the results may not be clear when clusters overlap. (Tan et al., 2014, pp. 546–547)[^20]

I would also repeat K-means using different initial centroids. (Tan et al., 2014, pp. 502–504)[^21] For example, in an Airbnb analysis, I would check whether the clusters have meaningful differences in price and availability. I would not depend on only one score. I would choose k based on both the evaluation results and the meaning of the clusters.

### Footnotes on Question 3
[^15]: Tan et al. (2014), Introduction to Data Mining, Chapter 8, Section 8.5, p. 535, Unsupervised and Supervised Cluster Evaluation. CDS 303, Week 13-2: Cluster Analysis (`week13_2_cluster_analysis (2).pdf`), Slides 18–19.

[^16]: Tan et al. (2014), Chapter 2, pp. 64–65, Normalization or Standardization; Chapter 8, p. 497, Algorithm 8.1. CDS 303, Week 1-2: Data (`week1_2_data.pdf`), Slide 47; Week 13-1: Cluster Analysis (`week13_1_cluster_analysis (1).pdf`), Slides 13–16.

[^17]: Tan et al. (2014), Chapter 8, p. 500, Equation 8.1; Section 8.5.5, pp. 546–547, Determining the Correct Number of Clusters. CDS 303, Week 13-1: Cluster Analysis (`week13_1_cluster_analysis (1).pdf`), Slide 17; Week 13-2: Cluster Analysis (`week13_2_cluster_analysis (2).pdf`), Slides 33–34.

[^18]: CDS 303, Week 13-2: Cluster Analysis (`week13_2_cluster_analysis (2).pdf`), Slide 21, Cohesion and Separation. Tan et al. (2014), Chapter 8, p. 537, Equation 8.11, for the SSE concept. The numerical example is from the lecture.

[^19]: Tan et al. (2014), Chapter 8, p. 535; Section 8.5.2, pp. 541–542, The Silhouette Coefficient. CDS 303, Week 13-2: Cluster Analysis (`week13_2_cluster_analysis (2).pdf`), Slides 20 and 23–25.

[^20]: Tan et al. (2014), Chapter 8, Section 8.5.5, pp. 546–547, Example 8.13 and Figures 8.32–8.33.

[^21]: Tan et al. (2014), Chapter 8, pp. 502–504, Initial Centroid Selection. CDS 303, Week 13-1: Cluster Analysis (`week13_1_cluster_analysis (1).pdf`), Slides 19–21. The Airbnb example is a proposed application, not an actual analysis result.

### Question 4. Curse of Dimensionality

Why do distance-based methods like k-NN and k-means struggle in high dimensions, and what would you do about it?

#### My Answer

Having more features does not always mean that we can get better results. I think this is especially important for KNN and K-means because both methods use distances. KNN predicts a class using its nearest neighbors. K-means assigns each data point to the closest centroid. (Tan et al., 2014, pp. 224–226, 497)[^22]

In Week 11, we learned about the curse of dimensionality. When the number of features increases, we need much more data to describe the space. If we do not have enough data, it becomes sparse. We also learned that high-dimensional data can increase the risk of noise and the amount of computation. (Tan et al., 2014, pp. 51–52; Week 11-1, Slide 7)[^23]

This becomes a problem for KNN because it is harder to find neighbors that are actually similar. It is also a problem for K-means because distances between points become less meaningful. As a result, the classification performance or the quality of the clusters may decrease. (Tan et al., 2014, pp. 51–52)[^23]

I would also check the scale of the features. There is an example in our textbook using height and weight. Height ranges from 1.5 to 1.85 meters, while weight ranges from 90 to 250 pounds. Without scaling, weight may have a much larger effect on the distance calculation. (Tan et al., 2014, p. 227)[^24]

I would first use z-score standardization when the features have different scales. However, this only changes their scales. It does not reduce the number of features. (Tan et al., 2014, pp. 64–65)[^25]

For the dimensionality problem, I would try feature selection. This keeps some of the original features and removes unnecessary ones. Another option is feature extraction, such as PCA. It creates new features by combining the original ones. (Tan et al., 2014, pp. 51–54)[^26]

Our Week 11 lecture also suggests collecting more training data and using domain knowledge. I would use domain knowledge to decide which features are actually useful for the problem. (Week 11-1, Slide 8; Tan et al., 2014, pp. 51–52)[^27]

After reducing the number of features, I would check the results again. For KNN, I would compare classification performance. For K-means, I would check cohesion and separation. (Tan et al., 2014, pp. 186–187, 535–537)[^28] I would keep fewer features if they give useful results. I do not think using every available feature is always necessary.

### Footnotes on Question 4

[^22]: Tan et al. (2014), Introduction to Data Mining, Chapter 5, Section 5.2, pp. 224–226, Nearest-Neighbor Classifiers; Chapter 8, p. 497, Algorithm 8.1. CDS 303, Week 4-2: Nearest Neighbor (`week4_2_knn-1.pdf`), Slides 3–5; Week 13-1: Cluster Analysis (`week13_1_cluster_analysis (1).pdf`), Slides 13–17.

[^23]: Tan et al. (2014), Chapter 2, Section 2.3.3, pp. 51–52, The Curse of Dimensionality. CDS 303, Week 11-1: Dimensionality reduction (`week11_1_dimensionality_reduction.pdf`), Slides 6–7.

[^24]: Tan et al. (2014), Chapter 5, Section 5.2, p. 227, Height and Weight Example. CDS 303, Week 4-2: Nearest Neighbor (`week4_2_knn-1.pdf`), Slides 9–10.

[^25]: Tan et al. (2014), Chapter 2, pp. 64–65, Normalization or Standardization. CDS 303, Week 1-2: Data (`week1_2_data.pdf`), Slide 47.

[^26]: Tan et al. (2014), Chapter 2, Sections 2.3.3–2.3.4, pp. 51–54, Dimensionality Reduction and Feature Subset Selection. CDS 303, Week 11-1: Dimensionality reduction (`week11_1_dimensionality_reduction.pdf`), Slides 9–11.

[^27]: CDS 303, Week 11-1: Dimensionality reduction (`week11_1_dimensionality_reduction.pdf`), Slide 8, Potential Solutions to the Curse of Dimensionality. Tan et al. (2014), Chapter 2, pp. 51–52, for the dimensionality problem.

[^28]: Tan et al. (2014), Chapter 4, Section 4.5, pp. 186–187, Model Evaluation; Chapter 8, pp. 535–537, Unsupervised Cluster Evaluation. CDS 303, Week 3-1: Model Overfitting (`week3_1_overfitting.pdf`), Slides 16–18; Week 13-2: Cluster Analysis (`week13_2_cluster_analysis (2).pdf`), Slide 20.

### Question 5. PCA Before Classification

> Walk me through using PCA before training a classifier: what preprocessing it needs, how you choose the number of components, and when it can hurt.

#### My Answer

I would consider PCA when there are many numerical features, especially when some features contain similar information. The purpose of PCA is to reduce dimensions while keeping as much variance as possible. (Tan et al., 2014, pp. 52, 685–686)[^29]

Before applying PCA, I would separate the input features from the target labels. I would also split the data into training and test sets. If there are missing numerical values, I could use the mean of the training data to fill them. (Tan et al., 2014, pp. 40–41, 148–149, 186)[^30]

In Week 11, we learned four main steps of PCA.

The first step is standardization. I would use z-score standardization when the features have different scales. This is important because PCA is affected by the scale of the features. (Tan et al., 2014, pp. 64–65; Week 11-1, Slide 28)[^31]

Next, I would calculate the covariance matrix and find the eigenvalues and eigenvectors. Eigenvalues tell me how much variance each component explains. Eigenvectors show the directions of the new components. PC1 explains the most variance. The next components are perpendicular to the previous ones. (Tan et al., 2014, pp. 685–687)[^32]

For the third step, I would choose the number of principal components. We learned three possible rules in class:

- Keep at least 80% of the total variance.
- Keep components with above-average variance.
- Look at the scree plot.

These are useful guidelines, but I would not treat them as fixed rules. (Week 11-1, Slides 31 and 33; Tan et al., 2014, p. 688)[^33]

There is an Iris example in our textbook. PC1 explains 92.5% of the variance, and PC2 explains 5.3%.

92.5% + 5.3% = 97.8%

We can reduce four features to two components and still keep most of the variance. However, this does not mean that the classification accuracy is 97.8%. (Tan et al., 2014, pp. 688–689)[^34]

The last step is transforming the original features into the selected components. I would fit the preprocessing and PCA using only the training data. I would use the same transformation for the test data. (Tan et al., 2014, pp. 184, 186, 687–688)[^35]

One thing I would be careful about is that PCA does not use class labels to choose components. A component with low variance could still be useful for classification. PCA also only considers linear combinations of the original features. (Tan et al., 2014, pp. 52, 685–687; Week 11-1, Slide 39)[^36]

So, I would compare the classifier with and without PCA using validation data. I would check the final result on separate test data. (Tan et al., 2014, pp. 184, 186–187)[^37] I would not use PCA if it removes information that the classifier needs.

### Footnotes on Question 5

[^29]: Tan et al. (2014), Introduction to Data Mining, Chapter 2, p. 52, Linear Algebra Techniques for Dimensionality Reduction; Appendix B, Section B.1.1, pp. 685–686. CDS 303, Week 11-1: Dimensionality reduction (`week11_1_dimensionality_reduction.pdf`), Slides 9 and 13–15.

[^30]: Tan et al. (2014), Chapter 2, pp. 40–41, Missing Values; Chapter 4, pp. 148–149, Classification, and p. 186, Holdout Method. CDS 303, Week 1-2: Data (`week1_2_data.pdf`), Slide 29; Week 3-3: Decision tree, Lab 2 (`week3_3_Lab2.pdf`), Slides 11–12.

[^31]: Tan et al. (2014), Chapter 2, pp. 64–65, Normalization or Standardization. CDS 303, Week 11-1: Dimensionality reduction (`week11_1_dimensionality_reduction.pdf`), Slides 28 and 39; Week 3-3: Decision tree, Lab 2 (`week3_3_Lab2.pdf`), Slide 13.

[^32]: Tan et al. (2014), Appendix B, Section B.1.1, pp. 685–687, Principal Components Analysis. CDS 303, Week 11-1: Dimensionality reduction (`week11_1_dimensionality_reduction.pdf`), Slides 17–23 and 30.

[^33]: CDS 303, Week 11-1: Dimensionality reduction (`week11_1_dimensionality_reduction.pdf`), Slides 31 and 33, Rules of Thumb for Selecting Principal Components. Tan et al. (2014), Appendix B, p. 688, for the scree plot.

[^34]: Tan et al. (2014), Appendix B, p. 688, Example B.2, Iris Data; p. 689, Figure B.2. The cumulative explained variance is calculated from the textbook values.

[^35]: Tan et al. (2014), Appendix B, pp. 687–688, PCA Transformation; Chapter 4, pp. 184 and 186, Model Selection and Holdout Method. CDS 303, Week 11-1: Dimensionality reduction (`week11_1_dimensionality_reduction.pdf`), Slides 34–36; Week 3-3: Decision tree, Lab 2 (`week3_3_Lab2.pdf`), Slides 11–13. Fitting PCA and preprocessing only on training data is an application of these concepts.

[^36]: Tan et al. (2014), Chapter 2, p. 52; Appendix B, pp. 685–687, the variance-based objective of PCA. CDS 303, Week 11-1: Dimensionality reduction (`week11_1_dimensionality_reduction.pdf`), Slide 39, Pros and cons. The possible loss of class-related information is an inference from the objective of PCA.

[^37]: Tan et al. (2014), Chapter 4, pp. 184, 186–187, Validation and Model Evaluation. CDS 303, Week 3-1: Model Overfitting (`week3_1_overfitting.pdf`), Slides 16–18; Week 3-3: Decision tree, Lab 2 (`week3_3_Lab2.pdf`), Slides 11–12.

---

## Appendix: AI-Generated Answers and Critiques

* AI Tool: ChatGPT (OpenAI)

The AI was asked the same five interview questions. The original AI responses are included below, followed by a critique of each response.

### Appendix 1. Fraud Detection

#### AI-Generated Answer

A model with 95% accuracy is not necessarily good for fraud detection because the dataset is highly imbalanced. Since only 2% of the transactions are fraudulent, a model that predicts every transaction as normal would achieve 98% accuracy.

I would evaluate the model using a confusion matrix, precision, recall, F1-score, and ROC curves. Recall is particularly important because missing fraudulent transactions can cause financial losses.

To improve the model, I would consider oversampling the minority class, undersampling the majority class, or using class weights. Adjusting the classification threshold could also help.

Finally, I would evaluate the model on separate test data and consider the costs of false positives and false negatives.

#### My Critique

I think the AI explains the main problem correctly. It calculates the baseline accuracy of 98%. It also understands why recall is important in fraud detection.

However, when I first read the answer, it felt like a list of methods. It mentions precision, recall, and the F1-score, but it does not explain what each measure means. An interviewer might ask how a model with 98% accuracy can still be a bad model.

In my main answer, I used 1,000 transactions as an example. I calculated both accuracy and recall. I think showing a recall of 0% makes the problem much easier to understand.

The AI also suggests oversampling and undersampling without explaining their problems. I included their disadvantages based on the textbook. I also explained why I would keep the original class distribution in the test set.

One thing I found useful in the AI answer was adjusting the classification threshold. I did not explain this method in detail in my main answer. It would be helpful to discuss how changing the threshold affects missed fraud cases and false alarms.

### Appendix 2. Loan-Default Prediction

#### AI-Generated Answer

Logistic regression, decision trees, and random forests can all be used for loan-default prediction.

Logistic regression is simple and relatively easy to interpret. It estimates the probability of default but may not capture complex relationships.

Decision trees can capture nonlinear patterns and provide understandable decision rules. However, they may overfit the training data.

Random forests combine multiple decision trees to improve prediction performance and reduce overfitting. Their main disadvantage is that they are more difficult to interpret.

I would start with logistic regression as a baseline and compare its performance with random forest and decision tree models. My final decision would depend on prediction performance and the importance of interpretability.

#### My Critique

The AI gives a clear comparison of the three models. I agree with its idea of starting with logistic regression. I also agree that prediction performance is not the only important thing in loan-default prediction.

What I wanted to know more about was how each model actually works. For example, the AI does not mention the sigmoid function. It also says that random forest combines many trees, but it does not explain bootstrap sampling or random feature selection.

An interviewer could ask why random forest can work better than one decision tree. I think I would need to explain how randomization makes the trees less similar to each other.

In my main answer, I used the loan-default example from Week 2. I also included the results from Table 5.5 in the textbook. I found this table useful because random forest did not always have better accuracy than a decision tree.

The AI mentions nonlinear patterns, which is something I could explain more in my answer. Overall, the AI helps me understand the basic differences, but the examples from class give me better reasons for choosing a model.

### Appendix 3. Choosing the Number of Clusters

#### AI-Generated Answer

To choose the number of clusters, I would use the elbow method and silhouette scores. The elbow method compares the within-cluster sum of squared distances for different values of k. The elbow represents a point where adding more clusters gives smaller improvements.

The silhouette score evaluates how closely each point fits its own cluster compared with other clusters. Higher silhouette scores generally indicate better-separated clusters.

Since there are no ground-truth labels, I would also examine cluster stability, visualization, and practical usefulness. A good clustering should contain meaningful groups that can be interpreted in the context of the problem.

I would choose k based on several evaluation methods rather than relying on only one score.

#### My Critique

I think the AI suggests useful methods for choosing the number of clusters. It explains the main ideas of the elbow method and silhouette scores. I also like that it considers the actual meaning of the clusters.

However, I wanted to see an example of how SSE changes when we increase k. Without an example, it is a little difficult to understand why the elbow method is useful.

In my main answer, I used the four data points from Week 13-2. I calculated an SSE of 10 for one cluster and 1 for two clusters. I also explained why I would not simply choose the smallest SSE.

Another question an interviewer might ask is what to do when there is no clear elbow. Example 8.13 in the textbook helps explain this problem. The result can be difficult to understand when clusters overlap.

The AI also mentions cluster stability and visualization. I think visualization is a useful point that I could explain more. Looking at the clusters could help me understand the results instead of just looking at numbers.

Both answers have useful points, but the calculations from class make the main answer more specific.

### Appendix 4. Curse of Dimensionality

#### AI-Generated Answer

Distance-based methods struggle in high dimensions because data becomes sparse and distances between points become less informative. The difference between nearby and distant points may become smaller relative to their overall distances.

For KNN, this makes it difficult to identify meaningful nearest neighbors. For K-means, it makes it harder to assign points to meaningful clusters.

I would first standardize the features to prevent variables with large scales from dominating distance calculations. I would then remove irrelevant or redundant features or apply dimensionality reduction methods such as PCA.

Collecting more data and choosing an appropriate distance measure may also help. I would compare the model performance before and after dimensionality reduction.

#### My Critique

The AI explains the main problem well. It connects the curse of dimensionality to both KNN and K-means. It also gives several possible solutions.

However, I noticed that some points from Week 11 were missing. We learned that high-dimensional data can increase the risk of noise and the amount of computation. The AI mainly focuses on sparsity and distance.

I also think the difference between standardization and dimensionality reduction needs more explanation. An interviewer might ask whether standardization alone can solve the curse of dimensionality. It changes the scale of the features, but the number of features stays the same.

In my main answer, I used the height and weight example from the textbook. This example helped me understand why scaling is important. I also explained feature selection and feature extraction separately.

One useful point from the AI answer is choosing an appropriate distance measure. We also discussed proximity measures in the KNN lecture. I think I could connect that topic to this question in more detail.

Overall, I would keep the main ideas from the AI answer, but I would add the explanations and examples from our course.

### Appendix 5. PCA Before Classification

#### AI-Generated Answer

Before applying PCA, I would handle missing values, separate the input features from the target variable, and split the dataset into training and testing sets.

I would standardize the features and fit PCA using only the training data. The same fitted transformation should then be applied to the test data.

To choose the number of components, I would examine the explained variance and scree plot. I would also use cross-validation to compare the performance of classifiers trained with different numbers of components.

PCA can hurt classification performance because it preserves directions with high variance rather than directions that necessarily separate classes. It may remove useful information and make the transformed features harder to interpret.

I would compare the classifier with and without PCA before making a final decision.

#### My Critique

I think this AI answer is useful because it explains the process of applying PCA before classification. It also explains that PCA should be fitted using only the training data. This is an important point.

However, it does not explain how PCA actually creates principal components. It does not mention the covariance matrix, eigenvalues, or eigenvectors. I think these concepts are important because they help explain how PCA reduces dimensions.

An interviewer might ask how many components I would keep and why. The AI mentions explained variance and the scree plot, but it does not give a specific example.

In my main answer, I followed the four steps from Week 11. I also included the three rules of thumb that we learned in class. The Iris example from the textbook shows that two components can explain 97.8% of the total variance.

I also found the AI's suggestion about cross-validation useful. It could help me compare different numbers of components instead of only following the 80% rule.

Overall, the AI explains the practical process well. The main answer adds more details about how PCA works and why the number of components matters.

---

## References

### Textbook

Tan, P.-N., Steinbach, M., & Kumar, V. (2014).
*Introduction to Data Mining*. First Edition.

### Course Lecture Materials

CDS 303 - Scientific Data Mining, Fall 2026.

- Week 1-2: Data (`week1_2_data.pdf`)
- Week 2-2: Classification – Basic Concepts and Techniques (`week2_2_basic_classification.pdf`)
- Week 3-1: Model Overfitting (`week3_1_overfitting.pdf`)
- Week 3-3: Imbalanced Class Problem (`week3_2_imbalanced_classes.pdf`)
- Week 3-3: Decision tree, Lab 2 (`week3_3_Lab2.pdf`)
- Week 4-1: Ensemble Techniques (`week4_1_ensemble-1.pdf`)
- Week 4-2: Nearest Neighbor (`week4_2_knn-1.pdf`)
- Week 6-1: Artificial Neural Networks (1) (`week6_1_ann(1).pdf`)
- Week 11-1: Dimensionality reduction (`week11_1_dimensionality_reduction.pdf`)
- Week 13-1: Cluster Analysis (1) (`week13_1_cluster_analysis (1).pdf`)
- Week 13-2: Cluster Analysis (2) (`week13_2_cluster_analysis (2).pdf`)

Specific textbook pages and lecture slide numbers are provided in the footnotes.

### AI Use Statement

ChatGPT (OpenAI) was used to help draft and revise the answers and critiques, check calculations, organize references, and generate the AI responses included in the appendix.

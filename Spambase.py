from sklearn.model_selection import train_test_split
X = data.iloc[:, :-1]   
y = data.iloc[:, -1] 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=0, stratify=y)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, accuracy_score
from sklearn.neural_network import MLPClassifier

param_grid_mlp = {
    'hidden_layer_sizes': [(50,), (100,), (50,50)],
    'activation': ['relu', 'tanh'],
    'alpha': [0.0001, 0.001],
    'learning_rate_init': [0.001, 0.01]
}

mlp = MLPClassifier(max_iter=500, random_state=0)

grid_mlp = GridSearchCV(
    mlp,
    param_grid_mlp,
    cv=5,
    scoring='f1',
    n_jobs=-1
)

grid_mlp.fit(X_train, y_train)
best_mlp = grid_mlp.best_estimator_

print("Meilleurs hyperparamètres MLP :", grid_mlp.best_params_)
# Meilleurs hyperparamètres MLP : {'activation': 'relu', 'alpha': 0.0001, 'hidden_layer_sizes': (50,), 'learning_rate_init': 0.001}
from sklearn.ensemble import RandomForestClassifier

param_grid_rf = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

rf = RandomForestClassifier(random_state=0)

grid_rf = GridSearchCV(
    rf,
    param_grid_rf,
    cv=5,
    scoring='f1',
    n_jobs=-1
)

grid_rf.fit(X_train, y_train)
best_rf = grid_rf.best_estimator_

print("Meilleurs hyperparamètres RF :", grid_rf.best_params_)
# Meilleurs hyperparamètres RF : {'max_depth': 20, 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 100}
from sklearn.svm import SVC

param_grid_svm = {
    'gamma': ['scale', 0.01, 0.1],
    'kernel': ['rbf']
}

svm = SVC(probability=True)

grid_svm = GridSearchCV(
    svm,
    param_grid_svm,
    cv=5,
    scoring='f1',
    n_jobs=-1
)

grid_svm.fit(X_train, y_train)
best_svm = grid_svm.best_estimator_

print("Meilleurs hyperparamètres SVM :", grid_svm.best_params_)
# Meilleurs hyperparamètres SVM : {'C': 10, 'gamma': 0.01, 'kernel': 'rbf'}
models = {
    "PMC": best_mlp,
    "Random Forest": best_rf,
    "SVM": best_svm
}

for name, model in models.items():
    y_pred = model.predict(X_test)
    print(f"\n{name}")
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

for name, model in models.items():
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap='Blues')
    plt.title(f"Matrice de confusion - {name}")
    plt.show()

from sklearn.metrics import roc_curve, auc

plt.figure(figsize=(8,6))

for name, model in models.items():
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_proba = model.decision_function(X_test)

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.2f})")

plt.plot([0,1], [0,1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Courbes ROC")
plt.legend()
plt.grid()
plt.show()

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
y_proba_rf = best_rf.predict_proba(X_test)[:, 1]
precision, recall, thresholds = precision_recall_curve(y_test, y_proba_rf)

ap = average_precision_score(y_test, y_proba_rf)

plt.figure(figsize=(8,6))
plt.plot(recall, precision, label=f"Random Forest (AP = {ap:.2f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Courbe Precision-Recall")
plt.legend()
plt.grid()
plt.show()

# Evaluation score f1

from sklearn.metrics import f1_score

f1_scores = []

for t in thresholds:
    y_pred_t = (y_proba_rf >= t).astype(int)
    f1_scores.append(f1_score(y_test, y_pred_t))

f1_scores = np.array(f1_scores)
best_threshold = thresholds[np.argmax(f1_scores)]

print("Seuil optimal :", best_threshold)
print("Meilleur F1-score :", f1_scores.max())
y_pred_opt = (y_proba_rf >= best_threshold).astype(int)

from sklearn.metrics import classification_report, confusion_matrix

print(classification_report(y_test, y_pred_opt))
print(confusion_matrix(y_test, y_pred_opt))

# Amélioration du seuil :

target_recall = 0.95
idx = np.where(recall >= target_recall)[0][-1]
threshold_recall = thresholds[idx]

y_pred_recall = (y_proba_rf >= threshold_recall).astype(int)

print("Seuil pour recall ≥ 95 % :", threshold_recall)
print(classification_report(y_test, y_pred_recall))
print(confusion_matrix(y_test, y_pred_recall))

#LDA

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

lda = LinearDiscriminantAnalysis()
lda.fit(X_train, y_train)
y_pred_lda = lda.predict(X_test)

from sklearn.metrics import accuracy_score, classification_report

print("LDA")
print("Accuracy :", accuracy_score(y_test, y_pred_lda))
print(classification_report(y_test, y_pred_lda))
y_proba_lda = lda.predict_proba(X_test)[:, 1]
from sklearn.metrics import precision_recall_curve, average_precision_score

precision, recall, thresholds = precision_recall_curve(y_test, y_proba_lda)
ap = average_precision_score(y_test, y_proba_lda)

plt.figure(figsize=(8,6))
plt.plot(recall, precision, label=f"LDA (AP = {ap:.2f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Courbe Precision-Recall - LDA")
plt.legend()
plt.grid()
plt.show()
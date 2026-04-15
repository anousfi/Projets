import pandas as pd

columns = [
    'word_freq_make','word_freq_address','word_freq_all','word_freq_3d',
    'word_freq_our','word_freq_over','word_freq_remove','word_freq_internet',
    'word_freq_order','word_freq_mail','word_freq_receive','word_freq_will',
    'word_freq_people','word_freq_report','word_freq_addresses','word_freq_free',
    'word_freq_business','word_freq_email','word_freq_you','word_freq_credit',
    'word_freq_your','word_freq_font','word_freq_000','word_freq_money',
    'word_freq_hp','word_freq_hpl','word_freq_george','word_freq_650',
    'word_freq_lab','word_freq_labs','word_freq_telnet','word_freq_857',
    'word_freq_data','word_freq_415','word_freq_85','word_freq_technology',
    'word_freq_1999','word_freq_parts','word_freq_pm','word_freq_direct',
    'word_freq_cs','word_freq_meeting','word_freq_original','word_freq_project',
    'word_freq_re','word_freq_edu','word_freq_table','word_freq_conference',
    'char_freq_;','char_freq_(','char_freq_[','char_freq_!','char_freq_$',
    'char_freq_#','capital_run_length_average','capital_run_length_longest',
    'capital_run_length_total','class'
]

data = pd.read_csv("spambase.data", header=None, names=columns)
print(data.shape)      # devrait afficher (4601, 58) ou (4600, 58)
print(data.head())
print(data["class"].value_counts())
print(data.info())
print(data.isnull().sum())
data.describe()
data.groupby("class").mean()

# Corrélation avec la variable cible
corr_class = data.corr()["class"].sort_values(ascending=False)

# Top 10 variables corrélées positivement
print("Top 10 corrélations positives :\n", corr_class.head(10))

# Top 10 corrélations négatives
print("\nTop 10 corrélations négatives :\n", corr_class.tail(10))


from sklearn.model_selection import train_test_split
X = data.iloc[:, :-1]   
y = data.iloc[:, -1] 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=0, stratify=y)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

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


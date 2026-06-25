import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, MaxAbsScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import classification_report, roc_auc_score

print("--- STARTING EXECUTION ---")

df_c = pd.read_csv('loan_prediction.csv')
df_c.columns = df_c.columns.str.strip().str.lower()
df_c = df_c.drop(columns=['loan_id'], errors='ignore').dropna()

df_c['loan_status'] = df_c['loan_status'].astype(str).str.strip().str.lower()
df_c['loan_status'] = df_c['loan_status'].map({'approved': 1, 'rejected': 0, 'yes': 1, 'no': 0, 'y': 1, 'n': 0, '1': 1, '0': 0})

X_c = pd.get_dummies(df_c.drop(columns=['loan_status']), drop_first=True)
y_c = df_c['loan_status']

Xc_train, Xc_test, yc_train, yc_test = train_test_split(X_c, y_c, test_size=0.3, random_state=99, stratify=y_c)

scaler_c = RobustScaler()
Xc_train_s = scaler_c.fit_transform(Xc_train)
Xc_test_s = scaler_c.transform(Xc_test)

knn = KNeighborsClassifier(n_neighbors=5, weights='distance')
knn.fit(Xc_train_s, yc_train)
print("KNN Report:\n", classification_report(yc_test, knn.predict(Xc_test_s)))
print("KNN AUC:", roc_auc_score(yc_test, knn.predict_proba(Xc_test_s)[:, 1]))

svc = SVC(class_weight='balanced', random_state=99)
svc.fit(Xc_train_s, yc_train)
print("SVC Report:\n", classification_report(yc_test, svc.predict(Xc_test_s)))
print("SVC AUC:", roc_auc_score(yc_test, svc.decision_function(Xc_test_s)))

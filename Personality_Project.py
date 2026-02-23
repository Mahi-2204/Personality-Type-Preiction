
# coding: utf-8

# In[2]:


"""
!pip install numpy
!pip install pandas
!pip install matplotlib
!pip install seaborn
!pip install scikit-learn
!pip install openpyxl
"""


# In[4]:


import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn


# In[5]:


import warnings
warnings.filterwarnings('ignore')


# In[6]:


os.getcwd()


# In[7]:


os.listdir()


# In[11]:


df=pd.read_excel("personality_dataset.xlsx")


# In[12]:


df.head()


# In[13]:


df.tail()


# In[14]:


df.shape


# In[15]:


df.info()


# In[16]:


df.dtypes


# In[17]:


df.isnull()


# In[18]:


df.isnull().sum()


# In[19]:


df.columns


# In[20]:


X=df.drop('Personality_Type', axis=1)


# In[21]:


Y=df['Personality_Type']


# In[22]:


X.head()


# In[24]:


Y.head()


# In[28]:


from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()


# In[31]:


for column in X.columns:
    X[column]=le.fit_transform(X[column])


# In[34]:


Y=le.fit_transform(Y)
Y=pd.Series(Y)


# In[35]:


X.head()


# In[36]:


Y.head()


# In[38]:


plt.figure()
sns.countplot(x=Y)
plt.title("Distribution of Personality Types")
plt.xlabel("Personality Type")
plt.ylabel("Count")
plt.show()


# In[39]:


from sklearn.model_selection import train_test_split


# In[40]:


X_train, X_test, Y_train, Y_test= train_test_split(X, Y, test_size=0.3, random_state=1)


# In[42]:


#Model 1- Logistic Regression


# In[43]:


from sklearn.linear_model import LogisticRegression


# In[44]:


lr_model=LogisticRegression(max_iter=1000)


# In[45]:


lr_model.fit(X_train, Y_train)


# In[46]:


Y_pred_lr=lr_model.predict(X_test)


# In[47]:


from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# In[48]:


lr_accuracy= accuracy_score(Y_test, Y_pred_lr)
print("Logistic Regression Accuracy=",lr_accuracy)


# In[51]:


print("Logistic Regression Classification report",(classification_report(Y_test, Y_pred_lr)))


# In[52]:


cm_lr=confusion_matrix(Y_test,Y_pred_lr)
print("Logistic Regression Confusion Matrix",cm_lr)


# In[55]:


#Model 2- KNN (K Nearest Neighbors)


# In[56]:


from sklearn.neighbors import KNeighborsClassifier


# In[57]:


knn_model=KNeighborsClassifier(n_neighbors=5)


# In[58]:


knn_model.fit(X_train, Y_train)


# In[59]:


Y_pred_knn=knn_model.predict(X_test)


# In[60]:


from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# In[63]:


knn_accuracy=accuracy_score(Y_test,Y_pred_knn)
print("KNN Accuracy",knn_accuracy)


# In[96]:


cm_knn=confusion_matrix(Y_test, Y_pred_knn)
print("Confusion Matrix",cm_knn)


# In[66]:


print("Classification report", (classification_report(Y_test, Y_pred_knn)))


# In[67]:


#Model 3- Decision Tree


# In[68]:


from sklearn.tree import DecisionTreeClassifier


# In[69]:


dt_model=DecisionTreeClassifier(random_state=1)


# In[70]:


dt_model.fit(X_train, Y_train)


# In[71]:


Y_pred_dt=dt_model.predict(X_test)


# In[72]:


from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# In[74]:


dt_accuracy= accuracy_score(Y_test, Y_pred_dt)
print("Accuracy=",dt_accuracy)


# In[75]:


cm_dt=confusion_matrix(Y_test, Y_pred_dt)
print("Confusion Matrix=",cm_dt)


# In[76]:


print("Classification_report=",(classification_report(Y_test, Y_pred_dt)))


# In[77]:


#Model 4- Random Forest Classifier


# In[78]:


from sklearn.ensemble import RandomForestClassifier


# In[79]:


rf_model=RandomForestClassifier(n_estimators=100, random_state=1)


# In[80]:


rf_model.fit(X_train, Y_train)


# In[81]:


Y_pred_rf=rf_model.predict(X_test)


# In[82]:


from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# In[93]:


rf_accuracy=accuracy_score(Y_test, Y_pred_rf)
print("Accuracy=", rf_accuracy)


# In[85]:


cm_rf=confusion_matrix(Y_test, Y_pred_rf)
print("Confusion Matrix=", cm_rf)


# In[86]:


print("Classification Report=", classification_report(Y_test, Y_pred_rf))


# In[89]:


feature_importance=pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(8,5))
feature_importance.plot(kind="bar")
plt.title("Feature Importance- Random Forest")
plt.xlabel("Features")
plt.ylabel("Importance Score")
plt.show()


# In[90]:


#Accuracy Comparison Bar Graph


# In[94]:


model_names=["Logistic Regression", "KNN", "Decision Tree", "Random Forest"]
accuracies=[lr_accuracy, knn_accuracy, dt_accuracy, rf_accuracy]
plt.figure(figsize=(9,5))
plt.bar(model_names, accuracies)
plt.xlabel("Models")
plt.ylabel("Accuracies")
plt.title("Accuracy Comparison Of Models")
plt.ylim(0,1)
plt.show()


# In[95]:


#Compare Confusion Matrices


# In[97]:


#Logistic Regression
plt.figure(figsize=(4,3))
sns.heatmap(cm_lr, annot=True, fmt="d", cmap="Blues")
plt.title("Logistic Regression")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# In[99]:


#KNN
plt.figure(figsize=(4,3))
sns.heatmap(cm_knn, annot=True, fmt="d", cmap="Blues")
plt.title("K Nearest Neighbors")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# In[100]:


#Decision Tree
plt.figure(figsize=(4,3))
sns.heatmap(cm_dt, annot=True, fmt="d", cmap="Blues")
plt.title("Decision Tree")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# In[101]:


#Random Forest
plt.figure(figsize=(4,3))
sns.heatmap(cm_rf, annot=True, fmt="d", cmap="Blues")
plt.title("Rnadom Forest")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


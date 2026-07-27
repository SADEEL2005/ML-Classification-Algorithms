# part 1: import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from  sklearn.preprocessing import  OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix

# part 2: import dataset
ds=pd.read_csv('healthcare-dataset-stroke-data.csv')
ds = ds.drop(columns=['id'])
x=ds.iloc[:,:-1].values
y=ds.iloc[:,-1].values
#print(x)
#print(y)
print(ds.isnull().sum())
print('*'*100)
# part 3: taking care of missing data
imputer=SimpleImputer(missing_values=np.nan,strategy='mean')
x[:, 8:9] = imputer.fit_transform(x[:, 8:9])
# part 4: encoder the categorical data
ct=ColumnTransformer(transformers=[('encoder', OneHotEncoder(),[0,4,5,6,9])],remainder="passthrough")
x=np.array(ct.fit_transform(x))
print(x)
print('*'*100)
# part4: split the dataset to train set & test set
x_train,x_test ,y_train,y_test= train_test_split(x,y,test_size=0.25,random_state=42 )
# part 5: building Decision Tree & Random Forest Classifier
classifier_DT= DecisionTreeClassifier (criterion='entropy',random_state=42)
classifier_RF= RandomForestClassifier (n_estimators=100,criterion='entropy',random_state=42)
classifier_DT.fit(x_train,y_train)
classifier_RF.fit(x_train,y_train)
#part 6 :Decision Tree Prediction
y_pred_DT=classifier_DT.predict(x_test)
y_pred_RF=classifier_RF.predict(x_test)
new_value=[['Male',75,1,0,'No','Private','Rural',164.7,32,'Unknown']]
new_value=ct.transform(new_value)
print(f'classifier_DT={classifier_DT.predict(new_value)}')
print(f'classifier_RF={classifier_RF.predict(new_value)}')
print('*'*100)
# part 7: Accuracy & Confusion Martix
cm_DT=confusion_matrix(y_test,y_pred_DT)
print(f'Decision_Tree={cm_DT}')
cm_RF=confusion_matrix(y_test,y_pred_RF)
print(f'Random_Forest={cm_RF}')
accuracy_DT=accuracy_score(y_test,y_pred_DT)
print(f'Decision_Tree={accuracy_DT:.4f}')
accuracy_RF=accuracy_score(y_test,y_pred_RF)
print(f'Random_Forest={accuracy_RF:.4f}')
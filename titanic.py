import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

#Load data
df = pd.read_csv('Titanic-Dataset.csv')
#Clean data 
df = df[['Pclass','Sex','Age','Fare','Survived']]
df['Age'].fillna(df['Age'].median(),inplace=True)
df['Sex'] = df['Sex'].map({'male':0,'female':1})
df.dropna(inplace=True)
#Split data
X = df[['Pclass','Sex','Age','Fare']]
y = df['Survived']
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)
#Train model
model = RandomForestClassifier()
model.fit(X_train,y_train)
#Test
accuracy = model.score(X_test,y_test)
print(f'Accuracy:{accuracy*100:.2f}%')
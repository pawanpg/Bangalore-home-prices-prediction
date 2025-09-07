import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import matplotlib
matplotlib.rcParams["figure.figsize"] = (20,10)

dff = pd.read_csv("bengaluru_house_prices.csv")
# print(df1.head())
# print(df1.shape,df1.columns)
# print(df1.groupby('area_type')['area_type'].agg('count'))
# print(df1['area_type'].unique(),'\n',df1['area_type'].value_counts())

# # drop the features  are not required to build model
df1 = dff.drop(['area_type','society','balcony','availability'],axis='columns')
# print(df2.shape,df2.head())

# # Data Cleaning: Handle NA values

# print(df2.isnull().sum())
df2 = df1.dropna() # function to drop na value instead of dropping we can do replace by mean or last or next value
# print(df3.isnull().sum())

# print(df3['size'].unique())
df3 = df2.copy()
df3['bhk'] = df2['size'].apply(lambda x: int(x.split(' ')[0]))
# print(df3.bhk.unique())
# print(df3[df3.bhk>20])

# print(df3.total_sqft.unique())

def is_float(x):
    try:
        float(x)
    except:
        return False
    return True

# print(df3[~df3['total_sqft'].apply(is_float)].head(10))

def convert_sqft_to_num(x):
    tokens = x.split('-')
    if len(tokens) == 2:
        return (float(tokens[0])+float(tokens[1]))/2
    try:
        return float(x)
    except:
        return None
# print(convert_sqft_to_num('3421222') , convert_sqft_to_num('4 - 5'),convert_sqft_to_num('45meter'))

df4 = df3.copy()
df4.total_sqft = df4.total_sqft.apply(convert_sqft_to_num)
df4 = df4[df4.total_sqft.notnull()]
# print(df4.head(2))

df5 = df4.copy()

# # creating a new feature

df5['price_per_sqft'] = df5['price']*100000/df5['total_sqft']
# print(df5.head())

# df5_stats = df5['price_per_sqft'].describe()
# print(df5_stats)
# print(len(df5.location.unique()))

# #   locations which is a categorical variable. We need to apply dimensionality reduction technique here to reduce number of locations

df5.location = df5.location.apply(lambda x: x.strip())
location_stats = df5['location'].value_counts(ascending=False)
# print(location_stats)
# print(location_stats.values.sum())
# print(len(location_stats[location_stats<=10]))
location_stats_less_than_10 = location_stats[location_stats<=10]
# print(location_stats_less_than_10)
df5.location = df5.location.apply(lambda x: 'other' if x in location_stats_less_than_10 else x)
# print(len(df5.location.unique()),df5.head(10))


#  # Outlier Removal Using Business Logic (Extreme variation in data points)

# # Let consider normally square ft per bedroom is 300 (i.e. 2 bhk apartment is minimum 600 sqft. If you have for
# # example 400 sqft apartment with 2 bhk than that seems suspicious and can be removed as an outlier. We will remove
# # such outliers by keeping our minimum thresold per bhk to be 300 sqft

# print(df5[df5['total_sqft']/df5.bhk<300].head())
# print(df5.shape)

df6 = df5[~(df5['total_sqft']/df5.bhk<300)]
# print(df6.shape)


# # Outlier Removal Using Standard Deviation and Mean

# print(df6.price_per_sqft.describe())

# # Here we find that min price per sqft is 267 rs/sqft whereas max is 12000000, this shows a wide
# # variation in property prices. We should remove outliers per location using mean and one standard deviation

def remove_pps_outliers(df):
    df_out = pd.DataFrame()
    for key, subdf in df.groupby('location'):
        m = np.mean(subdf.price_per_sqft)
        st = np.std(subdf.price_per_sqft)
        reduced_df = subdf[(subdf.price_per_sqft>(m-st)) & (subdf.price_per_sqft<=(m+st))]
        df_out = pd.concat([df_out,reduced_df],ignore_index=True)
    return df_out
df7 = remove_pps_outliers(df6)
# print(df7.shape,'\n',df6.head())


# # Let's check if for a given location how does the 2 BHK and 3 BHK property prices look like

def plot_scatter_chart(df,location):
    bhk2 = df[(df['location']==location) & (df.bhk==2)]
    bhk3 = df[(df['location']==location) & (df.bhk==3)]
    matplotlib.rcParams['figure.figsize'] = (15, 10)
    plt.scatter(bhk2.total_sqft, bhk2.price, color='blue', label='2 BHK', s=50)
    plt.scatter(bhk3.total_sqft, bhk3.price, marker='+', color='green', label='3 BHK', s=50)
    plt.xlabel("Total Square Feet Area")
    plt.ylabel("Price (Lakh Indian Rupees)")
    plt.title(location)
    plt.legend()
    plt.show()

# plot_scatter_chart(df7,'Hebbal')
# plot_scatter_chart(df7,'Rajaji Nagar')


# # We should also remove properties where for same location, the price of (for example) 3 bedroom apartment is less than 2
# # bedroom apartment (with same square ft area). What we will do is for a given location, we will build a dictionary of
# # stats per bhk, i.e.
# # {
# #     '1' : {
# #         'mean': 4000,
# #         'std: 2000,
# #         'count': 34
# #     },
# #     '2' : {
# #         'mean': 4300,
# #         'std: 2300,
# #         'count': 22
# #     },
# # }
# # Now we can remove those 2 BHK apartments whose price_per_sqft is less than mean price_per_sqft of 1 BHK apartment

def remove_bhk_outliers(df):
    exclude_indices = np.array([])
    for location, location_df in df.groupby('location'):
        bhk_stats = {}
        for bhk, bhk_df in location_df.groupby('bhk'):
            bhk_stats[bhk] = {
                'mean': np.mean(bhk_df.price_per_sqft),
                'std': np.std(bhk_df.price_per_sqft),
                'count': bhk_df.shape[0]
            }
        for bhk, bhk_df in location_df.groupby('bhk'):
            stats = bhk_stats.get(bhk-1)
            if stats and stats['count']>5:
                exclude_indices = np.append(exclude_indices, bhk_df[bhk_df.price_per_sqft<(stats['mean'])].index.values)
    return df.drop(exclude_indices,axis='index')
df8 = remove_bhk_outliers(df7)
# print(df8.shape)
#  # to plot the graph
# plot_scatter_chart(df8,'Hebbal')
# plot_scatter_chart(df8,'Rajaji Nagar')


# matplotlib.rcParams["figure.figsize"] = (20,10)
# plt.hist(df8.price_per_sqft,rwidth=0.8)
# plt.xlabel("Price Per Square Feet")
# plt.ylabel("Count")
# plt.show()

# matplotlib.rcParams["figure.figsize"] = (20,10)
# plt.hist(df8.bath,rwidth=0.8)
# plt.xlabel("Number of bathrooms")
# plt.ylabel("Count")
# plt.show()

# print(df8.bath.unique())
# print(df8[df8.bath>10])

#  # if you have 4 bedroom home and even if you have bathroom in all 4 rooms plus one guest bathroom,
#  # you will have total bath = total bed + 1 max. Anything above that is an outlier or a data error and can be removed

# print(df8[df8.bath>df8.bhk+2])
df9 = df8[df8.bath<df8.bhk+2]
# print(df9.shape,df9.head(2))
df10 = df9.drop(['size','price_per_sqft'],axis='columns')
# print(df10.shape,df10.head(5))

# # before building model  need to convert location from text to numeric and for that we are using one hot encoding

dummies = pd.get_dummies(df10.location).astype(int)
# print(dummies.head(3))

df11 = pd.concat([df10,dummies.drop('other',axis='columns')],axis='columns')
# print(df11.head())
df12 = df11.drop('location',axis='columns')
# print(df12.head(2),df12.shape)

# # Starting  to build a model now


X = df12.drop(['price'],axis='columns') # independent variables
# print(X.head(3),X.shape)

y = df12.price # dependent variable
# print(y.head(3),y.shape)

# # to split the data into training dataset and testing dataset
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=10)

# # using linear regression
from sklearn.linear_model import LinearRegression
lr_clf = LinearRegression()
lr_clf.fit(X_train,y_train)
print(lr_clf.score(X_test,y_test))

#  #  now to check the model is not like an high variance by using K fold validation

from sklearn.model_selection import ShuffleSplit
from sklearn.model_selection import cross_val_score
cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=0)
print(cross_val_score(LinearRegression(), X, y, cv=cv))

# # We can see that in 5 iterations we get a score above 80% all the time.Now want to test few other
# # algorithms for regression to see if we can get even better score. We will use GridSearchCV for this purpose

from sklearn.model_selection import GridSearchCV

from sklearn.linear_model import Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def find_best_model_using_gridsearch(X,y):
    algos = {
        'linear_regression' : {
                'model': Pipeline([
                ('scaler', StandardScaler()),   # handles normalization
                ('lr', LinearRegression())
            ]),
            'params': {
                'lr__fit_intercept': [True, False]
            }
        },
        'lasso': {
            'model': Lasso(),
            'params': {
                'alpha': [1,2],
                'selection': ['random', 'cyclic']
            }
        },
        'decision_tree': {
            'model': DecisionTreeRegressor(),
            'params': {
                'criterion' : ['squared_error', 'friedman_mse'],
                'splitter': ['best','random']
            }
        }
    }
    scores = []
    cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=0)
    for algo_name, config in algos.items():
        gs = GridSearchCV(config['model'], config['params'], cv=cv, return_train_score=False)
        gs.fit(X, y)
        scores.append({
            'model': algo_name,
            'best_score': gs.best_score_,
            'best_params': gs.best_params_
        })

    return pd.DataFrame(scores, columns=['model', 'best_score', 'best_params'])


result = find_best_model_using_gridsearch(X, y)
# print(result[['model','best_score','best_params']])
# # Based on above results we can say that LinearRegression gives the best score. Hence we will use that.

# def predict_price(location,sqft,bath,bhk):
#     loc_index = np.where(X.columns==location)[0][0]
#
#     x = np.zeros(len(X.columns))
#     x[0] = sqft
#     x[1] = bath
#     x[2] = bhk
#     if loc_index >= 0:
#         x[loc_index] = 1
#     return lr_clf.predict([x])[0]

print(X.columns)

def predict_price(location,sqft,bath,bhk):
    x = pd.DataFrame(np.zeros((1, len(X.columns))), columns=X.columns)

    # Fill numeric features
    x.iloc[0, 0] = sqft
    x.iloc[0, 1] = bath
    x.iloc[0, 2] = bhk

    if location in X.columns:
        x.loc[0, location] = 1

    return lr_clf.predict(x)[0]

print(predict_price('1st Phase JP Nagar',1000, 2, 2))
print(predict_price('1st Phase JP Nagar',1000, 3, 3))
print(predict_price('Indira Nagar',1000, 2, 2))

# # Export the tested model to a pickle file

import pickle
with open('banglore_home_prices_model.pickle','wb') as ff:
    pickle.dump(lr_clf,ff)

import json
columns = {
    'data_columns' : [col.lower() for col in X.columns]
}
with open("columns.json","w") as f:
    f.write(json.dumps(columns))


import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.linear_model import Lasso
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer













from sklearn.base import BaseEstimator, TransformerMixin

class HaversineWeightedEncoder(BaseEstimator, TransformerMixin):
    
    def __init__(self, categorical_cols):
        self.categorical_cols = categorical_cols
        self.haversine_col = "log_haversine"
        self.categories_ = {}

    def fit(self, X, y=None):
        """
        Запоминает уникальные категории в указанных столбцах.
        """
        X_df = X.copy()
        
        for col in self.categorical_cols:
            # Запоминаем все уникальные значения, которые нужно закодировать
            self.categories_[col] = X_df[col].unique()
            
        return self

    def transform(self, X):
        """
        Применяет преобразование: создает новые колонки, 
        где вместо 1 используется значение из 'haversine_col'.
        """
        # Убеждаемся, что работаем с копией и что это DataFrame
        X_processed = X.copy()
        
        # Проверяем, что колонка с весами существует
        if self.haversine_col not in X_processed.columns:
            raise ValueError(f"Столбец весов '{self.haversine_col}' не найден в данных.")
        
        # Получаем значения весов
        weights = X_processed[self.haversine_col].values
        
        # Список новых колонок для последующего удаления
        cols_to_drop = []

        for col in self.categorical_cols:
            cols_to_drop.append(col) # Исходную колонку нужно будет удалить
            
            # Итерация по всем уникальным категориям, которые мы запомнили в fit
            for category in self.categories_[col]:
                # Создаем имя новой колонки
                new_col_name = f"{col}_{category}"
                
                # Создаем булеву маску для текущей категории
                is_category = (X_processed[col] == category)
                
                # Инициализируем новую колонку нулями
                X_processed[new_col_name] = 0.0
                
                # Присваиваем значение haversine (вес) там, где категория совпадает
                # (там, где is_category равно True)
                X_processed.loc[is_category, new_col_name] = weights[is_category]
        
        # Удаляем исходные категориальные колонки
        X_processed = X_processed.drop(columns=cols_to_drop)
        
        return X_processed












def haversine(lat1, lng1, lat2, lng2):
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    earth_rad = 6371
    lat = lat2 - lat1
    lng = lng2 - lng1
    d = np.sin(lat * 0.5) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(lng * 0.5) ** 2
    h = 2 * earth_rad * np.arcsin(np.sqrt(d))
    return h



Data = pd.read_csv("C:/Users/user/Downloads/train/train.csv", index_col="id")
Test = pd.read_csv("C:/Users/user/Downloads/train/test.csv", index_col="id")
y_Test = pd.read_csv("C:/Users/user/Downloads/train/sample_submission.csv", index_col="id")
Data = Data.drop("dropoff_datetime", axis=1)
Data['pickup_datetime'] = pd.to_datetime(Data["pickup_datetime"])
Data["trip_duration"] = np.log1p(Data["trip_duration"])
Data["weekday"] = Data["pickup_datetime"].dt.day_of_week
Data["month"] =  Data["pickup_datetime"].dt.month
Data["hour"] = Data["pickup_datetime"].dt.hour
Data["anomaly"] = (Data["pickup_datetime"].dt.normalize().isin(["2016-01-23", "2016-01-24"])).astype(int)
Data["yearday"] = Data["pickup_datetime"].dt.day_of_year
Data["haversine"] = haversine(Data["pickup_latitude"], Data["pickup_longitude"], Data["dropoff_latitude"], Data["dropoff_longitude"])
Data["log_haversine"] = np.log1p(Data["haversine"])
Data["heavy_traffic"] = ((Data["weekday"] < 5) & (Data["hour"] > 7) & (Data["hour"] < 18)).astype(int)
Data["light_traffic"] = ((Data["hour"] < 6)).astype(int)


M1 = 1.0
B1 = 114.7
M2 = -0.619
B2 = -5.04
L1_pickup_below = Data['pickup_latitude'] < (M1 * Data['pickup_longitude'] + B1)
L2_pickup_below = Data['pickup_latitude'] < (M2 * Data['pickup_longitude'] + B2)
Data['pickup_zone_1'] = (L1_pickup_below & L2_pickup_below).astype(int)
Data['pickup_zone_2'] = (L1_pickup_below & ~L2_pickup_below).astype(int)
L1_dropoff_below = Data['dropoff_latitude'] < (M1 * Data['dropoff_longitude'] + B1)
L2_dropoff_below = Data['dropoff_latitude'] < (M2 * Data['dropoff_longitude'] + B2)
Data['dropoff_zone_1'] = (L1_dropoff_below & L2_dropoff_below).astype(int)
Data['dropoff_zone_2'] = (L1_dropoff_below & ~L2_dropoff_below).astype(int)

def trans(a):
    if a == 1:
        return 1
    else:
        return 0
Data["vendor_id"] = Data["vendor_id"].map(trans)
def trans1(a):
    if a == "N":
        return 0
    else:
        return 1
Data["store_and_fwd_flag"] = Data["store_and_fwd_flag"].map(trans1)


print("32090168")
print(Data.size)


MIN_LONG = -74.5
MAX_LONG = -73.7
MIN_LAT = 40.55
MAX_LAT = 40.9


pickup_mask = (
    (Data['pickup_longitude'] >= MIN_LONG) & (Data['pickup_longitude'] <= MAX_LONG) &
    (Data['pickup_latitude'] >= MIN_LAT) & (Data['pickup_latitude'] <= MAX_LAT)
)
dropoff_mask = (
    (Data['dropoff_longitude'] >= MIN_LONG) & (Data['dropoff_longitude'] <= MAX_LONG) &
    (Data['dropoff_latitude'] >= MIN_LAT) & (Data['dropoff_latitude'] <= MAX_LAT)
)
Data = Data[pickup_mask & dropoff_mask]
Q1 = Data['log_haversine'].quantile(0.25)
Q3 = Data['log_haversine'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
distance_mask = (Data['log_haversine'] >= lower_bound) & (Data['log_haversine'] <= upper_bound)
Data = Data[distance_mask]
moi_encoder = HaversineWeightedEncoder(categorical_cols=["hour", "weekday", "month"])
numeric_features = ['vendor_id', 'passenger_count', 'store_and_fwd_flag', 'heavy_traffic',
       'light_traffic', 'pickup_zone_1', 'pickup_zone_2', 'dropoff_zone_1',
       'dropoff_zone_2', 'pickup_centr', 'dropoff_centr']
categorical_features = ["weekday", "month", "hour", "log_haversine"]
Data.drop(columns=['pickup_datetime', 'yearday', 'haversine', 'pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude'], inplace=True)
print(Data.columns)
numeric_transformer1 = StandardScaler()
Data["log_haversine"] = numeric_transformer1.fit_transform(Data[["log_haversine"]])
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown="ignore")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", moi_encoder, categorical_features)
    ]
)

ridge_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", Ridge())
])

y_train = Data["trip_duration"]
Data.drop(columns=["trip_duration"], inplace=True)
centr_p_mask = (Data["pickup_zone_1"] != 1) & (Data["pickup_zone_2"] != 1)
Data["pickup_centr"] = 0
Data["pickup_centr"][centr_p_mask] = 1
centr_d_mask = (Data["dropoff_zone_1"] != 1) & (Data["dropoff_zone_2"] != 1)
Data["dropoff_centr"] = 0
Data["dropoff_centr"][centr_d_mask] = 1
print(Data.columns)
ridge_pipeline.fit(Data, y_train)
print("aaaaaaaaaaaaaaaaaaaaaaaaaaaaa")












Test['pickup_datetime'] = pd.to_datetime(Test["pickup_datetime"])
y_Test = np.log1p(y_Test)
Test["weekday"] = Test["pickup_datetime"].dt.day_of_week
Test["month"] =  Test["pickup_datetime"].dt.month
Test["hour"] = Test["pickup_datetime"].dt.hour
Test["anomaly"] = (Test["pickup_datetime"].dt.normalize().isin(["2016-01-23", "2016-01-24"])).astype(int)
Test["yearday"] = Test["pickup_datetime"].dt.day_of_year
Test["haversine"] = haversine(Test["pickup_latitude"], Test["pickup_longitude"], Test["dropoff_latitude"], Test["dropoff_longitude"])
Test["log_haversine"] = np.log1p(Test["haversine"])
Test["heavy_traffic"] = ((Test["weekday"] < 5) & (Test["hour"] > 7) & (Test["hour"] < 18)).astype(int)
Test["light_traffic"] = ((Test["hour"] < 6)).astype(int)


M1 = 1.0
B1 = 114.7
M2 = -0.619
B2 = -5.04
L1_pickup_below = Test['pickup_latitude'] < (M1 * Test['pickup_longitude'] + B1)
L2_pickup_below = Test['pickup_latitude'] < (M2 * Test['pickup_longitude'] + B2)
Test['pickup_zone_1'] = (L1_pickup_below & L2_pickup_below).astype(int)
Test['pickup_zone_2'] = (L1_pickup_below & ~L2_pickup_below).astype(int)
L1_dropoff_below = Test['dropoff_latitude'] < (M1 * Test['dropoff_longitude'] + B1)
L2_dropoff_below = Test['dropoff_latitude'] < (M2 * Test['dropoff_longitude'] + B2)
Test['dropoff_zone_1'] = (L1_dropoff_below & L2_dropoff_below).astype(int)
Test['dropoff_zone_2'] = (L1_dropoff_below & ~L2_dropoff_below).astype(int)

def trans(a):
    if a == 1:
        return 1
    else:
        return 0
Test["vendor_id"] = Test["vendor_id"].map(trans)
def trans1(a):
    if a == "N":
        return 0
    else:
        return 1
Test["store_and_fwd_flag"] = Test["store_and_fwd_flag"].map(trans1)
centr_p_mask = (Test["pickup_zone_1"] != 1) & (Test["pickup_zone_2"] != 1)
Test["pickup_centr"] = 0
Test["pickup_centr"][centr_p_mask] = 1
centr_d_mask = (Test["dropoff_zone_1"] != 1) & (Test["dropoff_zone_2"] != 1)
Test["dropoff_centr"] = 0
Test["dropoff_centr"][centr_d_mask] = 1


Test.drop(columns=['pickup_datetime', 'yearday', 'haversine', 'pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude'], inplace=True)
numeric_transformer2 = StandardScaler()
Test["log_haversine"] = numeric_transformer2.fit_transform(Test[["log_haversine"]])
y_pred = ridge_pipeline.predict(Test)
print((np.sqrt(sum((y_pred - y_Test["trip_duration"]) ** 2) / y_Test.shape[0])))
y_pred = np.expm1(y_pred)
predictions = pd.DataFrame()
new_test = pd.read_csv("C:/Users/user/Downloads/train/test.csv")
predictions["id"] = new_test["id"]
predictions["trip_duration"] = y_pred
predictions.set_index("id", inplace=True)
print(predictions.head)
predictions.to_csv("C:/Users/user/Downloads/train/submission14.csv")
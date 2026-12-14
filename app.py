import pickle
import numpy as np
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold
from sklearn.metrics import mean_absolute_error, precision_score, recall_score, classification_report
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score


st.set_page_config(
    page_title="DataFlow AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.session_state.setdefault("df", None)
st.session_state.setdefault("ml_df", None)

def reset_model():
    for key in ("trained_model", "predictions", "test_target", "problem_type", "model_name", "target", "comparison", "best_score", "training_config"):
        st.session_state.pop(key, None)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Operation",
    [
        "Home",
        "Upload Dataset",
        "Data understanding",
        "Data Cleaning",
        "Data transformation",
        "EDA",
        "Model Selection",
        "Model Evaluation",
        "Export Results"
    ]
)

if page == "Home":
    st.subheader("Welcome to the Data Analysis AI App!")
    st.write(
        "This app allows you to upload datasets, perform data cleaning, exploratory data analysis (EDA), and model selection."
    )
    st.write(
        "Use the sidebar to navigate through different operations."
    )
elif page == "Upload Dataset":
    uploaded_file = st.file_uploader("Choose a CSV or Excel file", type=["csv", "xlsx"])

    if uploaded_file is not None and st.button("Load Dataset"):
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.session_state.df = df  # Store the DataFrame in session state

        # CHANGE 1: remove the old model when a file is uploaded
        st.session_state.ml_df = df.copy()
        reset_model()

        st.success("Dataset uploaded successfully!")

    # CHANGE 2: the table is now shown only once
    if st.session_state.df is not None:
        st.dataframe(st.session_state.df)

elif page == "Data understanding":

    if st.session_state.df is not None:
        df = st.session_state.df
    else:
        st.warning("Please upload a dataset first.")
        st.stop()

    st.subheader("Dataset Overview")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Number of Rows", df.shape[0])
    col2.metric("Number of Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())
    col4.metric("Duplicate Rows", df.duplicated().sum())

    # Column information
    st.subheader("Column Information")

    column_info = pd.DataFrame({
        "Column Name": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(column_info)
    st.divider()

elif page == "Data Cleaning":

    if st.session_state.df is not None:

        df = st.session_state.ml_df.copy() if st.session_state.ml_df is not None else st.session_state.df.copy()

        st.subheader("Original Dataset")
        st.dataframe(df)

        if st.button("Auto Clean Dataset"):

            # 1. Clean column names
            df.columns = df.columns.astype(str).str.strip()

            # 2. Remove extra spaces
            for column in df.select_dtypes(include=["object", "string"]):
                df[column] = df[column].map(
                    lambda x: x.strip() if isinstance(x, str) else x
                )

            # 3. Handle inconsistent missing values
            df = df.replace(["", "NULL", "null", "NaN", "N/A"], pd.NA)

            # 4. Remove empty rows and columns
            df = df.dropna(how="all")
            df = df.dropna(axis=1, how="all")

            # 5. Correct data types
            df = df.convert_dtypes()

            # 6. Remove duplicate rows
            df = df.drop_duplicates()

            st.session_state.ml_df = df.copy()
            reset_model()

            # 7. Handle missing values
            for column in df.columns:

                if pd.api.types.is_numeric_dtype(df[column]):

                    if df[column].isna().any():
                        df[column] = df[column].astype(float)
                        df[column] = df[column].fillna(
                            df[column].median()
                        )

                else:

                    if not df[column].mode().empty:
                        df[column] = df[column].fillna(
                            df[column].mode()[0]
                        )

            # 8. Detect outliers
            outliers = {}

            for column in df.select_dtypes(include="number"):

                Q1 = df[column].quantile(0.25)
                Q3 = df[column].quantile(0.75)

                IQR = Q3 - Q1

                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR

                outliers[column] = (
                    (df[column] < lower) |
                    (df[column] > upper)
                ).sum()

            # Save cleaned dataset
            st.session_state.df = df

            st.success("Automatic Data Cleaning Completed!")

            st.subheader("Cleaned Dataset")
            st.dataframe(df)

            st.subheader("Outlier Detection")
            st.dataframe(
                pd.DataFrame(
                    list(outliers.items()),
                    columns=["Column", "Outlier Count"]
                )
            )

    else:

        st.warning("Please upload a dataset first.")

elif page == "Data transformation":

    if st.session_state.df is None:
        st.warning("Please upload a dataset first.")
        st.stop()

    df = st.session_state.df.copy()
    st.subheader("Data transformation")
    # CHANGE 8: explain what this page does
    st.write("Preview only: this shows how text columns become numbers.")

    categorical_columns = df.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    encoded = st.multiselect("Columns to one-hot encode", categorical_columns)

    # CHANGE 3: only preview the encoding, keep the original data safe
    if encoded:
        df = pd.get_dummies(df, columns=encoded, dtype=int)
        st.info("This is a preview. Model training encodes the columns automatically.")

    st.dataframe(df)

elif page == "EDA":

    if st.session_state.df is not None:
        df = st.session_state.df.copy()
        st.subheader("Dataset Preview")
        st.dataframe(df)
    else:
        st.warning("Please upload a dataset first.")
        st.stop()

    numerical = df.select_dtypes(include="number").columns
    categorical = df.select_dtypes(include=["object", "string", "category", "bool"]).columns

    st.write("Numerical columns:", list(numerical))
    st.write("Categorical columns:", list(categorical))

    graph_options = []
    if len(numerical) > 0:
        graph_options += ["Histogram", "Boxplot", "Scatter Plot", "Line Plot"]
    if len(categorical) > 0:
        graph_options += ["Count Plot", "Pie Chart", "Bar Chart"]

    if not graph_options:
        st.info("This dataset has no numerical or categorical columns for plotting.")
        st.stop()

    graph = st.selectbox("Select Graph Type", graph_options)

    if graph == "Histogram":
        column = st.selectbox("Select Column for Histogram", numerical)
        plt.figure(figsize=(10, 6))
        sns.histplot(df[column], kde=True)
        plt.title(f"Histogram of {column}")
        st.pyplot(plt)
        plt.close()
    elif graph == "Boxplot":
        column = st.selectbox("Select Column for Boxplot", numerical)
        plt.figure(figsize=(10, 6))
        sns.boxplot(x=df[column])
        plt.title(f"Boxplot of {column}")
        st.pyplot(plt)
        plt.close()
    elif graph == "Scatter Plot":
        x_column = st.selectbox("Select X-axis Column for Scatter Plot", numerical)
        y_column = st.selectbox("Select Y-axis Column for Scatter Plot", numerical)
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x=df[x_column], y=df[y_column])
        plt.title(f"Scatter Plot of {y_column} vs {x_column}")
        st.pyplot(plt)
        plt.close()
    elif graph == "Line Plot":
        x_column = st.selectbox("Select X-axis Column for Line Plot", numerical)
        y_column = st.selectbox("Select Y-axis Column for Line Plot", numerical)
        plt.figure(figsize=(10, 6))
        sns.lineplot(x=df[x_column], y=df[y_column])
        plt.title(f"Line Plot of {y_column} vs {x_column}")
        st.pyplot(plt)
        plt.close()
    elif graph == "Count Plot":
        column = st.selectbox("Select Column for Count Plot", categorical)
        plt.figure(figsize=(10, 6))
        sns.countplot(x=df[column])
        plt.title(f"Countplot of {column}")
        st.pyplot(plt)
        plt.close()
    elif graph == "Pie Chart":
        column = st.selectbox("Select Column for Pie Chart", categorical)
        plt.figure(figsize=(10, 6))
        df[column].value_counts().plot.pie(autopct='%1.1f%%')
        plt.title(f"Pie Chart of {column}")
        st.pyplot(plt)
        plt.close()
    elif graph == "Bar Chart":
        column = st.selectbox("Select Column for Bar Chart", categorical)
        plt.figure(figsize=(10, 6))
        df[column].value_counts().plot.bar()
        plt.title(f"Bar Chart of {column}")
        st.pyplot(plt)
        plt.close()

    if st.button("Automatic EDA report", key="automatic_eda_report"):
        for column in numerical:
            fig, ax = plt.subplots()
            sns.histplot(df[column], kde=True, ax=ax)
            st.pyplot(fig)
            plt.close(fig)

            fig, ax = plt.subplots()
            sns.boxplot(x=df[column], ax=ax)
            st.pyplot(fig)
            plt.close(fig)

        if len(numerical) >= 2:
            for i in range(len(numerical)):
                for j in range(i + 1, len(numerical)):
                    fig, ax = plt.subplots()
                    sns.scatterplot(x=df[numerical[i]], y=df[numerical[j]], ax=ax)
                    st.pyplot(fig)
                    plt.close(fig)

            # CHANGE 4: one heatmap for all numerical columns
            fig, ax = plt.subplots()
            sns.heatmap(df[numerical].corr(), annot=True, ax=ax)
            st.pyplot(fig)
            plt.close(fig)

        if len(categorical) >= 2:
            for i in range(len(categorical)):
                for j in range(i + 1, len(categorical)):
                    fig, ax = plt.subplots()
                    sns.countplot(x=df[categorical[i]], hue=df[categorical[j]], ax=ax)
                    st.pyplot(fig)
                    plt.close(fig)

        st.success("EDA report generated successfully!")

elif page == "Model Selection":
    st.subheader("Model Selection Page")

    if st.session_state.df is None:
        st.warning("Please upload a dataset first.")
        st.stop()

    df = st.session_state.ml_df.copy() if st.session_state.ml_df is not None else st.session_state.df.copy()
    st.caption("ML uses data before whole-dataset imputation.")
    if df.empty or not df.columns.is_unique:
        st.warning("Dataset is empty or has duplicate column names.")
        st.stop()
    st.dataframe(df)
    target = st.selectbox("Select Target Variable", df.columns)
    features = st.multiselect("Select Features for Model Training", df.columns[df.columns != target])
    if not features:
        st.warning("Select at least one feature.")
        st.stop()
    df = df.dropna(subset=[target])
    X = df[features].copy()
    y = df[target]
    if len(y) < 10 or y.nunique() < 2:
        st.warning("At least 10 valid rows and two distinct target values are required.")
        st.stop()

    # CHANGE 10: the user can correct the guessed problem type
    if pd.api.types.is_numeric_dtype(y):
        guess = 0 if y.nunique() <= 10 else 1
        problem = st.selectbox("Problem type", ["Classification", "Regression"], index=guess)
    else:
        problem = "Classification"

    st.info("Selected problem: " + problem)
    if problem == "Classification":
        y = y.astype(str)
    else:
        y = y.astype(float)
    config = (target, tuple(features), problem)
    if st.session_state.get("training_config") != config:
        reset_model()
        st.session_state.training_config = config

    st.subheader("Selected Features and Target Variable")
    st.write("Features:", list(features))
    st.write("Target Variable:", target)

    for col in X.select_dtypes(include=["object", "string", "category", "bool"]):
        X[col] = X[col].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
    for col in X.select_dtypes(include="number"):
        X[col] = X[col].astype(float).replace([np.inf, -np.inf], np.nan)

    # CHANGE 5: split the data only once, then show that same split
    class_counts = y.value_counts()
    can_stratify = problem == "Classification"
    if can_stratify and class_counts.min() < 2:
        st.warning("Each class needs at least two rows for a stratified split.")
        st.stop()

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y if can_stratify else None
        )
    except ValueError as error:
        st.error(f"Could not create the train-test split: {error}")
        st.stop()

    st.subheader("Train-Test Split")
    col1, col2 = st.columns(2)
    col1.metric("Training Set Size", X_train.shape[0])
    col2.metric("Testing Set Size", X_test.shape[0])

    st.subheader("Training Set")
    st.dataframe(X_train)

    st.subheader("Testing Set")
    st.dataframe(X_test)

    st.subheader("Machine Learning Model Selection")

    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()

    unsupported = set(features) - set(numeric_features) - set(categorical_features)
    if unsupported:
        st.warning("Unsupported features: " + ", ".join(map(str, unsupported)))
        st.stop()
    transformers = []
    if numeric_features:
        transformers.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features))
    if categorical_features:
        transformers.append((
            "categorical",
            # CHANGE 6: sparse_output=False so Naive Bayes also works with text columns
            Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
            categorical_features
        ))

    preprocessor = ColumnTransformer(transformers=transformers)

    if problem == "Regression":
        models = {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(),
            "Lasso Regression": Lasso(),
            "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
            "Random Forest Regressor": RandomForestRegressor(random_state=42),
            "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42),
            "K-Nearest Neighbors Regressor": KNeighborsRegressor(),
            "Support Vector Regressor": SVR()
        }
    else:
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree Classifier": DecisionTreeClassifier(random_state=42),
            "Random Forest Classifier": RandomForestClassifier(random_state=42),
            "Gradient Boosting Classifier": GradientBoostingClassifier(random_state=42),
            "K-Nearest Neighbors Classifier": KNeighborsClassifier(),
            "Support Vector Classifier": SVC(),
            "Gaussian Naive Bayes": GaussianNB()
        }

    def train_and_save(name):
        pipeline = Pipeline([("preprocessor", clone(preprocessor)), ("model", clone(models[name]))])
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        st.session_state.trained_model = pipeline
        st.session_state.predictions = predictions
        st.session_state.test_target = y_test
        st.session_state.problem_type = problem
        st.session_state.model_name = name
        st.session_state.target = target

    selection_mode = st.selectbox("Select model selection mode", ["Manual", "Automatic"])
    if selection_mode == "Manual":
        name = st.selectbox("Select a model", list(models))
        if st.button("Train model"):
            reset_model()
            st.session_state.training_config = config
            try:
                train_and_save(name)
                st.success(f"{name} trained successfully!")
            except (TypeError, ValueError) as error:
                st.error(f"Training failed: {error}")
    else:
        if st.button("Train all models"):
            reset_model()
            st.session_state.training_config = config
            if problem == "Regression":
                folds = min(5, len(y_train) // 2)
                cv = KFold(n_splits=folds, shuffle=True, random_state=42)
                scoring = "r2"
                metric = "CV R2 score"
            else:
                folds = min(5, int(y_train.value_counts().min()))
                if folds < 2:
                    st.error("Not enough training examples per class for cross-validation.")
                    st.stop()
                cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
                scoring = "f1_weighted"
                metric = "CV Weighted F1 score"
            results = []
            with st.spinner("Comparing models using cross-validation..."):
                for name, model in models.items():
                    pipeline = Pipeline([("preprocessor", clone(preprocessor)), ("model", clone(model))])
                    try:
                        scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring=scoring, error_score="raise")
                        results.append({"Model": name, metric: scores.mean(), "Error": ""})
                    except (TypeError, ValueError) as error:
                        results.append({"Model": name, metric: np.nan, "Error": str(error)})
            table = pd.DataFrame(results).sort_values(metric, ascending=False, na_position="last").reset_index(drop=True)
            st.session_state.comparison = table
            valid = table[np.isfinite(table[metric])]
            if valid.empty:
                st.error("No model completed cross-validation successfully.")
            else:
                best = valid.iloc[0]
                try:
                    train_and_save(best["Model"])
                    st.session_state.best_score = float(best[metric])
                except (TypeError, ValueError) as error:
                    st.error(f"Best model training failed: {error}")
        if "comparison" in st.session_state:
            st.dataframe(st.session_state.comparison, width="stretch")
        if "best_score" in st.session_state:
            st.success(f"Best Model: {st.session_state.model_name}")
            st.metric("Best CV Score", f"{st.session_state.best_score:.4f}")
            st.info("Open Model Evaluation for held-out test results.")

elif page == "Model Evaluation":
    if "trained_model" not in st.session_state:
        st.warning("Train a model first from the Model Selection page.")
        st.stop()
    problem = st.session_state.problem_type
    y_test = st.session_state.test_target
    predictions = st.session_state.predictions
    st.subheader("Model Evaluation")
    st.write("Model Name:", st.session_state.model_name)
    st.write("Problem Type:", problem)
    st.write("Target Variable:", st.session_state.target)
    cols = st.columns(4)
    if problem == "Regression":
        mse = mean_squared_error(y_test, predictions)
        metrics = {"R2 Score": r2_score(y_test, predictions), "MAE": mean_absolute_error(y_test, predictions), "MSE": mse, "RMSE": np.sqrt(mse)}
    else:
        metrics = {"Accuracy": accuracy_score(y_test, predictions), "Precision (weighted)": precision_score(y_test, predictions, average="weighted", zero_division=0), "Recall (weighted)": recall_score(y_test, predictions, average="weighted", zero_division=0), "F1 (weighted)": f1_score(y_test, predictions, average="weighted", zero_division=0)}
    for col, (name, value) in zip(cols, metrics.items()):
        col.metric(name, f"{value:.4f}")
    comparison = pd.DataFrame({"Actual": y_test.to_numpy(), "Predicted": predictions})
    st.dataframe(comparison)
    if problem == "Regression":
        fig, ax = plt.subplots()
        ax.scatter(y_test, predictions)
        lo = min(y_test.min(), predictions.min())
        hi = max(y_test.max(), predictions.max())
        ax.plot([lo, hi], [lo, hi], "--")
        ax.set(xlabel="Actual", ylabel="Predicted", title="Actual vs Predicted")
        st.pyplot(fig)
        plt.close(fig)
        fig, ax = plt.subplots()
        ax.scatter(predictions, y_test.to_numpy() - predictions)
        ax.axhline(0, linestyle="--")
        ax.set(xlabel="Predicted", ylabel="Residual", title="Residual Plot")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.subheader("Confusion Matrix")
        labels = sorted(set(y_test) | set(predictions))
        matrix = pd.crosstab(comparison["Actual"], comparison["Predicted"]).reindex(index=labels, columns=labels, fill_value=0)
        fig, ax = plt.subplots()
        sns.heatmap(matrix, annot=True, fmt="d", ax=ax)
        st.pyplot(fig)
        plt.close(fig)
        st.subheader("Classification Report")
        st.dataframe(pd.DataFrame(classification_report(y_test, predictions, output_dict=True, zero_division=0)).T)

elif page == "Export Results":

    if st.session_state.df is None:
        st.warning("Please upload a dataset first.")
        st.stop()

    st.subheader("Export Results")
    csv_data = st.session_state.df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download cleaned dataset",
        data=csv_data,
        file_name="cleaned_dataset.csv",
        mime="text/csv",
        width="stretch"
    )

    # CHANGE 13: also download the predictions and the model
    if "trained_model" in st.session_state:
        results = pd.DataFrame({
            "Actual": st.session_state.test_target.to_numpy(),
            "Predicted": st.session_state.predictions
        })
        st.download_button("Download predictions", results.to_csv(index=False), "predictions.csv")
        st.download_button("Download model", pickle.dumps(st.session_state.trained_model), "model.pkl")
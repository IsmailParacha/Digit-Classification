from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier


def get_models(random_state=42):
    """
    Define all ML models used in the project.

    Some models need scaling, especially Logistic Regression, SVM, and MLP.
    Tree-based models do not require scaling.
    """

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=random_state))
        ]),

        "Naive Bayes": GaussianNB(),

        "Linear SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="linear", random_state=random_state))
        ]),

        "RBF SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", C=10, gamma="scale", random_state=random_state))
        ]),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=None,
            random_state=random_state
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_state
        ),

        "Neural Network MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                max_iter=1000,
                random_state=random_state
            ))
        ])
    }

    return models
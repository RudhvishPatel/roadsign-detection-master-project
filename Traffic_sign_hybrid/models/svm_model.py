from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

def build_svm(C_values=[0.1, 1, 10], kernel='linear'):
    """
    Construct a GridSearchCV wrapper around an SVM.
    """
    param_grid = {'C': C_values}
    grid = GridSearchCV(SVC(kernel=kernel, probability=True),
                        param_grid=param_grid,
                        scoring='accuracy',
                        cv=5)
    return grid

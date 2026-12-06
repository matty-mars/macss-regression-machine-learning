'''
Linear regression

Matthew Martinez

Main file for linear regression and model selection.
'''

import numpy as np
from sklearn.model_selection import train_test_split
import util


class DataSet(object):
    '''
    Class for representing a data set.
    '''

    def __init__(self, dir_path):
        '''
        Class for representing a dataset, performs train/test
        splitting.

        Inputs:
            dir_path: (string) path to the directory that contains the
              file
        '''

        parameters_dict = util.load_json_file(dir_path, "parameters.json")
        self.feature_idx = parameters_dict["feature_idx"]
        self.name = parameters_dict["name"]
        self.target_idx = parameters_dict["target_idx"]
        self.training_fraction = parameters_dict["training_fraction"]
        self.seed = parameters_dict["seed"]
        self.labels, data = util.load_numpy_array(dir_path, "data.csv")

        # do standardization before train_test_split
        if(parameters_dict["standardization"] == "yes"):
            data = self.standardize_features(data)

        self.training_data, self.testing_data = train_test_split(data,
            train_size=self.training_fraction, test_size=None,
            random_state=self.seed)

    # data standardization
    def standardize_features(self, data): 
        '''
        Standardize features to have mean 0.0 and standard deviation 1.0.
        Inputs:
          data (2D NumPy array of float/int): data to be standardized
        Returns (2D NumPy array of float/int): standardized data
        '''
        mu = data.mean(axis=0) 
        sigma = data.std(axis=0) 
        return (data - mu) / sigma


class Model(object):
    '''
    Class for representing a model.
    '''

    def __init__(self, dataset, feature_idx):
        '''
        Construct a data structure to hold the model.
        Inputs:
            dataset: an dataset instance
            feature_idx: a list of the feature indices for the columns (of the
              original data array) used in the model.
        '''

        self.feature_idx = feature_idx
        self.target_idx = dataset.target_idx
        self.X_train = dataset.training_data
        self.y_train = dataset.labels

        X = util.prepend_ones_column(self.X_train[:, self.feature_idx])
        y = self.X_train[:, self.target_idx]
        self.beta = util.linear_regression(X, y)

        y_hat = util.apply_beta(self.beta, X)
        y_bar = np.mean(y)
        self.R2 = 1 - ((np.sum((y - y_hat) ** 2)) / (np.sum((y - y_bar) ** 2)))

    def __repr__(self):
        '''
        Format model as a string.
        '''

        features = [self.y_train[i] for i in self.feature_idx]
        
        return (f"{self.y_train[self.target_idx]} ~ {self.beta[0]:.6f}" 
                + "".join([f" {self.beta[i+1]:+.6f} * {feature}" 
                for  i, feature in enumerate(features)])
                + f"\n R2: {self.R2}"
                )
        
    def R2_test(self, dataset):
        """
        Calculate the R2 score of a trained model on test data

        Inputs:
          dataset: (DataSet object) a dataset
        Outputs:
          R2_test: an R2 value (float)
        """
        X_test = dataset.testing_data
        X_testing = util.prepend_ones_column(X_test[:, self.feature_idx])
        y_test = X_test[:, self.target_idx]

        y_hat_test = util.apply_beta(self.beta, X_testing)
        y_bar_test = np.mean(y_test)
        return 1 - ((np.sum((y_test - y_hat_test) ** 2)) 
                            / (np.sum((y_test - y_bar_test) ** 2)))


def compute_single_var_models(dataset):
    '''
    Computes all the single-variable models for a dataset

    Inputs:
        dataset: (DataSet object) a dataset

    Returns:
        List of Model objects, each representing a single-variable model
    '''
    
    return [Model(dataset, [index]) for index in dataset.feature_idx]


def compute_all_vars_model(dataset):
    '''
    Computes a model that uses all the feature variables in the dataset

    Inputs:
        dataset: (DataSet object) a dataset

    Returns:
        A Model object that uses all the feature variables
    '''

    return Model(dataset, dataset.feature_idx)


def compute_best_pair(dataset):
    '''
    Find the bivariate model with the best R2 value

    Inputs:
        dataset: (DataSet object) a dataset

    Returns:
        A Model object for the best bivariate model
    '''

    R2_record = 0

    for i, first_idx in enumerate(dataset.feature_idx):
        for second_idx in dataset.feature_idx[i+1:]:
            model = Model(dataset, [first_idx, second_idx])
            if model.R2 > R2_record:
                R2_record = model.R2 
                best_model = model

    return best_model


def forward_selection(dataset):
    '''
    Given a dataset with P feature variables, use forward selection to
    select models for every value of K between 1 and P.

    Inputs:
        dataset: (DataSet object) a dataset

    Returns:
        A list (of length P) of Model objects. The first element is the
        model where K=1, the second element is the model where K=2, and so on.
    '''

    best_indexes = []
    output_models = []

    for _ in range(len(dataset.feature_idx)):
        R2_record = 0
        best_K_model = None
        for feature in dataset.feature_idx:
            if feature not in best_indexes:
                model = Model(dataset, [feature] + best_indexes)
                if model.R2 > R2_record:
                    best_K_model = model
                    R2_record = model.R2
        best_indexes = best_K_model.feature_idx
        output_models.append(best_K_model)

    return output_models


def validate_model(dataset, model):
    '''
    Given a dataset and a model trained on the training data,
    compute the R2 of applying that model to the testing data.

    Inputs:
        dataset: (DataSet object) a dataset
        model: (Model object) A model that must have been trained
           on the dataset's training data.

    Returns:
        (float) An R2 value
    '''
    
    return model.R2_test(dataset)

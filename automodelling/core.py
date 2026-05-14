# core.py
# Copyright (c) Matthew Cord 2022. All rights reserved.
# Provided only for demonstration purposes.

"""
This library was created to speed up the process of calibrating machine learning models and generating output using Python. 

Everything you need can now be done in a single line of code!
"""

import math
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import (
    ks_2samp,
    probplot,
)
from sklearn.linear_model import (
    Lasso,
    Ridge,
    ElasticNet,
    LinearRegression,
    LassoCV,
    RidgeCV,
    ElasticNetCV,
)
from sklearn.neighbors import (
    NearestNeighbors,
    KNeighborsRegressor,
)
from sklearn.model_selection import (
    cross_val_score,
    GridSearchCV,
)
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.feature_selection import SequentialFeatureSelector
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------------------------
# Class definition
# ------------------------------------------------------------------------------

class AutoModel:
    
    def __init__(self,data,y,rs):
        self.data = data
        self.y = y
        self.rs = rs
        
    def _clean_data(self, standardise, transform=None):
        y_name = self.y
        X = self.data[0].drop(y_name, axis=1) # training data design matrix
        Xt = self.data[1].drop(y_name, axis=1) # test data design matrix
        y = self.data[0][y_name] # training data target variable
        yt = self.data[1][y_name] # test data target variable
        if standardise == True: # Standardise each column of design matrix
            X = (X-X.mean())/X.std() 
            Xt = (Xt-Xt.mean())/Xt.std() 
        if transform == 'log': # Log-transform target variable
            y = np.log(y)
            yt = np.log(yt)
        if transform == 'sqrt': # Sqrt-transform target variable
            y = y.pow(0.5)
            yt = yt.pow(0.5)
        return X, y, Xt, yt

    def _train_test_compare(self):
        train, test = self.data[0], self.data[1]
        cols = train.columns
        ks_pval = [ks_2samp(train[col],test[col]).pvalue for col in cols]
        ks_pval_series = pd.Series(ks_pval, index=cols)
        output_list = [train.mean().rename('Mean (training)'), 
                       test.mean().rename('Mean (test)'),
                       train.std().rename('Std dev (training)'),
                       test.std().rename('Std dev (test)'),
                       ks_pval_series.rename('KS test p-value')]
        output_series = pd.concat(output_list, axis=1).round(3)
        return output_series
    
    def _save_plot(self, name):
        """ name: str Name of plot"""
        # create Plots folder if doesn't exist:
        plots_dir = os.path.join(os.getcwd(), 'examples/Plots/')
        if not os.path.isdir(plots_dir):
            os.makedirs(plots_dir)
        # Save plot in png format in Plots folder:
        plt.savefig(plots_dir+name+'.png', bbox_inches='tight')

    def _plot_training_data(self,X,y,exclude_categorical=False):
        """exclude_categorical = True excludes categorical variables in
        correlation matrix. Note these are always excluded from the
        explanatory variables vs target plot"""
        # Plot of explanatory variables vs. target variable:
        # only include continuous (i.e. numeric) variables in plots:
        numeric_var_list = [] 
        for k in range(X.shape[1]):
            if len(X.iloc[:,k].value_counts()) >= 10:
                numeric_var_list.append(X.columns[k])
        Xnum = X[numeric_var_list]
        # create grid for plots:
        if Xnum.shape[1] > 1:
            nrow = math.floor(Xnum.shape[1]**0.5)
            ncol = math.ceil(Xnum.shape[1]**0.5)
            if nrow*ncol < Xnum.shape[1]:
                ncol += 1
            temp = (3*ncol,3*nrow)
            f, axs = plt.subplots(nrow, ncol, figsize=temp, sharey=True)
            # for each expl var, produce subplot and place in grid
            for ax, col in zip(axs.flat, Xnum.columns):
                sns.regplot(data=pd.concat([y,Xnum], axis=1), x=col, y=y.name, 
                            ax=ax, lowess=True, line_kws={'color':'orange'})
            for ax in axs.flat[Xnum.shape[1]:]: # remove any excess subplots
                ax.remove()
            # remove interior y axis labels
            if len(axs.shape) == 2:
                plt.setp(axs[:, 1:], ylabel='')
            else:
                plt.setp(axs[1:], ylabel='') 
            plot_name = f'Numeric explanatory variables vs. {y.name}'
            f.suptitle(plot_name, size = 13+0.5*ncol*2)
            f.tight_layout()
        elif Xnum.shape[1] == 1:
            sns.regplot(x=Xnum, y=y, lowess=True, line_kws={'color':'orange'})
            plot_name = f'{Xnum.columns[0]} vs. {y.name}'
        else:
            return
        self._save_plot(plot_name)
        plt.close()
        # Plot of correlation matrix of numeric explanatory variables:
        if exclude_categorical == True:
            correlation_matrix = Xnum.corr()
        else:
            correlation_matrix = X.corr() 
        ncol, colnames = correlation_matrix.shape[0], correlation_matrix.columns
        if ncol == 1:
            return # If only 1 variable, this plot is redundant.
        dim = max(ncol, 7)
        fig = plt.figure(figsize=(dim,dim), dpi=100)
        ax = fig.add_subplot(111)
        cax = ax.matshow(correlation_matrix)
        ax.set_xticks(range(ncol))
        ax.set_xticklabels(['']+colnames, rotation=90)
        ax.set_yticks(range(ncol))
        ax.set_yticklabels(['']+colnames)
        fig.colorbar(cax)
        for (i, j), z in np.ndenumerate(correlation_matrix):
            ax.text(j, i, '{:0.2f}'.format(z), ha='center', va='center')
        plt.title('\n\nCorrelation between explanatory variables\n')
        self._save_plot('Correlation matrix plot')
        plt.close()
    
    def _residual_plots(self, yt, yt_hat, model):
        model = model + ' - '
        plt.figure(figsize=(15,5.5))
        plt.suptitle('Residual diagnostic plots\n', fontsize=22)
        plt.subplot(122)
        probplot(yt-yt_hat, plot=sns.mpl.pyplot)
        plt.xlabel('Normal theoretical quantiles')
        plt.ylabel('Ordered residuals')
        plt.title('Q-Q plot of residuals')
        plt.subplot(121)
        plt.title(f'Predicted {yt.name} on test data vs. residuals')
        plt.scatter(yt_hat, yt-yt_hat)
        plt.xlabel(f'Predicted {yt.name}')
        plt.ylabel('Residual')
        self._save_plot(model+'Residual plots')
        plt.close()
    
    def _model_diagnostics(self, X, y, Xt, yt, model_object, transform, plot, model):
        y_hat = pd.Series(data=model_object.predict(X), index=X.index)
        yt_hat = pd.Series(data=model_object.predict(Xt), index=Xt.index, 
                           name='Predicted value')
        if plot == True:
            self._residual_plots(yt, yt_hat, model)
        yt_transform_dict = {'log': {'Test data exp(yhat)': np.exp(yt_hat)},
                             'sqrt': {'Test data yhat^2': np.power(yt_hat, 2)},
                             None: {'Test data yhat transformation': pd.NA} }
        return {'Training MSE': ((y-y_hat)**2).sum()/len(y),
                'Test MSE': ((yt-yt_hat)**2).sum()/len(yt), 
                'Training Null MSE': ((y-y.mean())**2).sum()/len(y),
                'Test Null MSE': ((yt-yt.mean())**2).sum()/len(yt), 
                'Training R-Squared': r2_score(y, y_hat),
                'Test R-Squared': r2_score(yt, yt_hat),
                'Test data yhat': yt_hat,
                **yt_transform_dict[transform] }

    def _variable_selection(self, X, y, Xt, yt, plot):
        # Variable selection procedure:
        # (method: identify the best LS-regression model with k expl vars 
        # (k=1,...,p-1) using backwards selection. Then compute the 5-fold CV 
        # MSE estimate of each of these models to identify best overall model)
        cv_mse = [None]*X.shape[1]
        sfs = [None]*X.shape[1]
        for k in range(1,X.shape[1]):
            # best model with k explanatory variables:
            sfs[k-1] = SequentialFeatureSelector(estimator=LinearRegression(),
                                                 scoring='neg_mean_squared_error',
                                                 direction='backward',
                                                 n_features_to_select=k).fit(X,y)
            Xk = X[X.columns[sfs[k-1].support_]]
            # 5-fold CV MSE estimate of that model:
            cv_mse[k-1] = cross_val_score(LinearRegression(), Xk, y, 
                                          scoring='neg_mean_squared_error').mean()
        cv_mse[-1] = cross_val_score(LinearRegression(), Xk, y, 
                                     scoring='neg_mean_squared_error').mean()
        if k == X.shape[1]: # i.e. if no variables are removed:
            selected_vars = X.columns #  list of the expl vars in best overall model
            dropped_vars = []
            X_new = X
            Xt_new = Xt
        else: # i.e. if at least 1 variable is removed:
            selected_vars = X.columns[sfs[np.argmax(cv_mse)].support_]
            dropped_vars = list(set(X.columns) - set(selected_vars))
            # new design matrix containing optimal expl vars...
            X_new = X[selected_vars] # ... for training data
            Xt_new = Xt[selected_vars] # ... for test data
        info1 = 'Explanatory variables are standardised (0 mean, 1 SD);\n'
        info2 = f'No. expl vars = {X.shape[1]};\nVariables '
        info3 = f'removed in variable selection procedure: {dropped_vars};\n'
        variable_selection_info = info1 + info2 + info3
        if plot == True: # No. expl vars vs. CV-estimated MSE plot:
            plt.figure(figsize=(5*1.6,5))
            plt.xlabel('Number of variables selected')
            plt.ylabel('5-fold cross-validation MSE estimate')
            plt.title('Variable selection procedure for linear regression model')
            temp = X_new.shape[1]+len(dropped_vars)+1
            plt.plot(range(1, temp), [-v for v in cv_mse])
            self._save_plot('reg - Variable selection plot')
            plt.close()
        return X_new, Xt_new, variable_selection_info, dropped_vars

    def penalised_regression(self, gamma, transform, plot, hyperparams):
        """
        Identify the optimal penalised linear regression model and estimate its 
        parameters using training data. Then, predict the target variable using 
        test data.
        
        High-level outline of the algorithm is as follows:
        (1) A variable selection procedure is used to select the optimal subset 
            of explanatory variables.
        (2) Multiple linear regression models with elastic net regularisation 
            are fit to the training data, each time using 5-fold 
            cross-validation to estimate the L1 ratio hyperparameter.
        (3) If the L1 ratio is below gamma, the lasso is used to model the data. 
            If it's above 1-gamma, ridge regression is used. Otherwise, the 
            elastic net is used.
        (4) Estimate the hyperparameters of the chosen regression model, again
            by applying 5-fold cross-validation to the training data.
        (5) Using the hyperparameters estimated in Step 4, calibrate the chosen 
            regression model with these hyperparameters to estimate model
            parameters (again, using the training data).
        (6) Using the chosen model, and its hyperparameters and parameters  
            estimated in Steps 3-5, use the design matrix of the test data to 
            generate predicted values of the test-data target variable.
        (7) Return output. This contains the chosen model and its parameters 
            and hyperparameters, the test data predictions, and various model 
            diagnostics. If plot is True, various plots are saved in CWD.
    
        Parameters
        ----------
        data : list
            List of two DataFrames. The DataFrames must have the same column 
            names and all columns must be numeric. The first is used as the 
            training data-set, the second as the test data-set.
            
        y : str
            Name of the target variable.
        
        gamma : float, default=0.1
            Cut-off point to put entire weight on either L1 or L2 penality 
            rather  than a weighted average. If the estimated L1 ratio < gamma, 
            L1 penalty is applied; if L1 ratio > (1-gamma), L2 penalty.
        
        rs : int, default=1
            Random state to ensure reproducability. Relevant for the
            cross-validation procedure used to select hyperparamter/s.
        
        transform : str, default=None
            Transformation to apply to the target variable. Options are 'log' 
            to natural log transform and 'sqrt' to square root transform. 
            If None, no transformation is applied.
        
        plot : bool, default=False
            If True, will produce the following:
            - Explanatory variable vs. target variable plots;
            - Variable selection plot;
            - Correlation matrix plot;
            - Residual diagnostic plots.
        
        Returns
        -------
        A pandas Series containing the estimated parameters and hyperparameters
        of the chosen model, test-data predictions, and model diagnostics.
        """
        # Check function arguments are valid:
        # Think below only exits for classes; if function only need sys.exit.
        if not isinstance(self.data, list):
            TypeError('data must be a list of two data frames')
        if [isinstance(v, pd.DataFrame) for v in self.data] != [True]*2:
            TypeError('data must be a list of two data frames')
        if False in self.data[0].columns == self.data[1].columns:
            ValueError('training and test data must have same column names')
        temp = pd.concat([self.data[0], self.data[1]], axis=1)
        X_types = set([str(v) for v in temp.dtypes])
        if not X_types.issubset(['int64', 'float64']):
            TypeError('all variables must be int64 or float64 type \
                       (categorical variables are not permitted since all \
                       explanatory variables will be standardised)')
        if False in self.data[0].dtypes == self.data[1].dtypes:
            ValueError('column types in training and test data must all match')
        if not isinstance(self.y, str):
            TypeError('y must be a string of the name of the target variable')
        if self.y not in self.data[0].columns:
            ValueError('target variable not included in data')
        if not isinstance(self.rs, int):
            TypeError('rs must be an integer')
        if gamma is None:
            gamma=0.1
        if not isinstance(gamma, float):
            TypeError('gamma must be a float')
        if gamma <= 0 or gamma > 0.5:
            ValueError('valid values for gamma ∈ (0, 0.5]')
        if self.rs not in range(0, 2**32 - 1):
            ValueError('rs must be between 0 and 2**32 - 1')
        if not isinstance(plot, bool):
            TypeError('plot must be bool type')
        if transform not in [None, 'log', 'sqrt']:
            ValueError('valid options for transform are: None, "log", "sqrt"')
        temp = pd.concat([self.data[0][self.y], self.data[1][self.y]])
        if transform != None and min(temp) <= 0:
            ValueError(f'All values of target variable must be positive for \
                       {transform} transformation')
        # convert hyperparams to empty dict if None:
        if hyperparams is None:
            hyperparams = {}
        # Clean and plot data:
        X, y, Xt, yt = self._clean_data(True, transform)
        if plot is True:
            self._plot_training_data(X,y)
        # identify optimal subset of explanatory variables to include:
        temp = self._variable_selection(X, y, Xt, yt, plot)
        X, Xt, variable_selection_info, dropped_vars = temp
        # Estimate elastic net hyperparam/s using 5-fold cross-validation:
        # (unless overridden, i.e. elastic net hyperparameter/s provided
        # or l1/l2 penalty is forced):
        def enet_hyperparams():
            """ 
            Calculates elastic net hyperparameters by 5-fold
            cross-validation (unless overridden)
            """
            if 'l1_ratio' not in hyperparams or 'alpha_en' not in hyperparams:
                l1_ratio_grid = list(np.arange(0.05,1,0.05)) + [0.02,0.09,0.91,0.98]
                elreg_cv = ElasticNetCV(l1_ratio=l1_ratio_grid, n_alphas=500, 
                                        random_state=self.rs, 
                                        max_iter=20000).fit(X,y)
                el_alpha = elreg_cv.alpha_
                l1_ratio = elreg_cv.l1_ratio_
            if 'l1_ratio' in hyperparams:
                l1_ratio = hyperparams['l1_ratio']
            if 'alpha_en' in hyperparams:
                el_alpha = hyperparams['alpha_en']
            return l1_ratio, el_alpha
        if 'penalty' not in hyperparams:
            l1_ratio, el_alpha = enet_hyperparams()
        else:
            if hyperparams['penalty'] == 'enet':
                l1_ratio, el_alpha = enet_hyperparams()
        # If l1/l2/enet penality is forced, run the relevant model:
        if 'penalty' in hyperparams:
            if hyperparams['penalty'] == 'l1':
                Model = Lasso
                ModelCV = LassoCV
                l1_ratio = pd.NA
            if hyperparams['penalty'] == 'l2':
                Model = Ridge
                ModelCV = RidgeCV
                l1_ratio = pd.NA
            if hyperparams['penalty'] == 'enet':
                Model = ElasticNet
        else:
            # Otherwise, select optimal penalised model based on gamma value:
            if l1_ratio > 1-gamma: # Select lasso if L1 ratio > (1-gamma)
                Model = Lasso
                ModelCV = LassoCV
            elif l1_ratio < gamma: # Select ridge if L1 ratio < gamma
                Model = Ridge
                ModelCV = RidgeCV
            else: # Select elastic net if L1 ratio ∈ [gamma, 1-gamma]
                Model = ElasticNet
        # Estimate parameters on training data:
        if Model in [Lasso, Ridge]: 
            alpha_grid = list(np.logspace(-4, 4, 300))
            if 'alpha' not in hyperparams:
                cv = ModelCV(alphas=alpha_grid).fit(X,y)
                alpha = cv.alpha_
                if cv.alpha_ in alpha_grid[0:4]+alpha_grid[-4:]:
                    warnings.warn('Selected alpha hyperparameter near grid boundary')
            else:
                alpha = hyperparams['alpha']
            model_object = Model(alpha=alpha).fit(X,y)
            if Model == Lasso:
                obj_func = 'OF: min{b} (1/2N)*RSS + alpha*||b||_1'
            else:
                obj_func = 'OF: min{b} RSS + alpha*(||b||_2)^2'
        else:
            model_object = Model(l1_ratio=l1_ratio,alpha=el_alpha).fit(X,y)
            obj_func_1 = 'EL OF: min{b} (1/2N)*RSS + α*LR*||b||_1 + 0.5*α*(1-LR)*'
            obj_func_2 = '(||b||_2)^2,\nwhere N=# train obs, α=alpha, LR=l1_ratio'
            obj_func = obj_func_1 + obj_func_2
        model_info = variable_selection_info + obj_func
        # Format output to return:
        slope_params_dict = {}
        for variable, param in zip(Xt.columns,model_object.coef_):
            slope_params_dict[variable] = round(param,3)
        args = X, y, Xt, yt, model_object, transform, plot, 'reg'
        output_dict = {'Model': Model.__name__, 
                       'L1 ratio (hyperparameter)': l1_ratio, 
                       'Alpha (hyperparameter)': round(model_object.alpha,4), 
                       'Intercept': round(model_object.intercept_,3), 
                       **slope_params_dict,
                       **self._model_diagnostics(*args),
                       'Training vs test analysis': self._train_test_compare(),
                       'Excluded variables': dropped_vars,
                       'info': model_info}
        output = pd.Series(output_dict, name='Value')
        return output
    
    def rforest(self, transform, plot, hyperparams):
        # Clean and plot data:
        X, y, Xt, yt = self._clean_data(False, transform)
        if plot is True:
            self._plot_training_data(X,y)
        # Estimate hyperparameter m, then fit model using this estimate:
        if hyperparams is None:
            m_grid = {'max_features': list(range(1,X.shape[1]-1))}
            temp_object = RandomForestRegressor(n_estimators=200, 
                                                random_state=self.rs,
                                                min_samples_leaf=5)
            cv = GridSearchCV(estimator=temp_object, param_grid=m_grid)
            m = cv.fit(X,y).best_estimator_.max_features
        else:
            m = hyperparams['m']
        model_object = RandomForestRegressor(n_estimators=1200, max_features=m, 
                                             random_state=self.rs, 
                                             oob_score=True,
                                             min_samples_leaf=5).fit(X,y)
        # Variable importance:
        variable_importance_temp = pd.Series(model_object.feature_importances_, 
                                             index=X.columns)*100
        variable_importance = variable_importance_temp.sort_values(ascending=False)
        if plot == True:
            plt.figure(figsize=(8*1.62,8))
            xlabel = variable_importance.index
            kwargs = {'x': xlabel, 'height': variable_importance, 
                      'color': 'dodgerblue'}
            for bar in plt.bar(**kwargs): # label each bar
                temp = bar.get_x()+bar.get_width()/2
                xpos, ypos = temp, round(bar.get_height(),1)
                plt.text(xpos, 1.002*ypos,'%r%%'%ypos, ha='center', va='bottom')
            plt.xticks(rotation=90)
            plt.title('Variable Importance Plot', fontsize=16)
            ylabel = 'Contribution (%) to RSS decrease (relative to null model)'
            plt.ylabel(ylabel, fontsize=12)
            self._save_plot(name='rforest - Variable importance plot')
            plt.close()
        temp = variable_importance.index
        variable_importance.index = [v+' (VI %)' for v in temp]
        # Format output to return:
        variable_importance_dict = variable_importance.round(1).to_dict()
        args = X, y, Xt, yt, model_object, transform, plot, 'rforest'
        output_dict = {'Model': 'Random Forest',
                       'm (hyperparameter)': m, 
                       **variable_importance_dict,
                       'Training OOB R-Squared': model_object.oob_score_, 
                       **self._model_diagnostics(*args),
                       'Training vs test analysis': self._train_test_compare()}
        output = pd.Series(output_dict, name='Value')
        return output

    def knn(self, transform, plot, hyperparams):
        # Clean and plot data:
        X, y, Xt, yt = self._clean_data(True, transform)
        if plot is True:
            self._plot_training_data(X,y)
        if int(X.shape[0]/X.shape[1]) <= 20:
            warning_temp = f'n/p = {int(X.shape[0]/X.shape[1])} is high - '
            warnings.warn(warning_temp+'consider reducing dimensionality')
        # Estimate hyperparameter K, then fit model using this estimate:
        if hyperparams is None or plot is True:
            K_grid_temp_1 = list(range(2,32,2))+list(range(35,105,5))
            K_grid_temp_2 = [v for v in K_grid_temp_1 if v < X.shape[0]/10]
            K_grid = {'n_neighbors': K_grid_temp_2}
            cv =  GridSearchCV(estimator=KNeighborsRegressor(), param_grid=K_grid)
            K = cv.fit(X,y).best_params_['n_neighbors']
        if hyperparams is not None:
            K = hyperparams['K']
        model_object = KNeighborsRegressor(n_neighbors=K).fit(X,y)
        # Plot of search to optimise hyperparameter K:
        if plot == True:
            K_output = pd.DataFrame(columns = ['CV-estimated R2', 'Std Dev'], 
                                    index = K_grid_temp_2) 
            K_output['CV-estimated R2'] = cv.cv_results_['mean_test_score']
            # SD of the 5 CV'ed R2's:
            adj_factor = 4**-0.5/5**-0.5  # to convert pop sd to sample sd
            K_output['Std Dev'] = cv.cv_results_['std_test_score']*adj_factor
            K_output['Upper'] = K_output['CV-estimated R2'] + K_output['Std Dev']
            K_output['Lower'] = K_output['CV-estimated R2'] - K_output['Std Dev']
            optimal_R2 = K_output[K_output.index == K]['CV-estimated R2']
            plt.figure(figsize=(7*1.62,7))
            plt.plot(K_output.index, K_output['CV-estimated R2'], 'k-')
            plt.fill_between(K_output.index, K_output['Lower'], K_output['Upper'],
                             alpha=0.3, facecolor='#56b4e9', linewidth=0)
            plt.scatter(K, optimal_R2, color = '#e69f00', marker='x', s=500)
            plt.title('K vs. Cross-validated R-Squared Estimate')
            plt.ylabel('5-fold Cross-validated R-Squared Estimate')
            plt.xlabel('K (no. nearest neighbours)')
            self._save_plot('knn - K hyperparameter search')
            plt.close()
        # Identifying the K nearest neighbours to each test obs 
        # (to return only, not utilised in the modelling):
        nearest_neighbours = NearestNeighbors(n_neighbors=K).fit(X)
        nearest_neighbours = nearest_neighbours.kneighbors(Xt)[1].tolist()
        temp = ' each test observation'
        series_name = f'{K} nearest (training) neighbours for' + temp
        nearest_neighbours_series = pd.Series(data = nearest_neighbours, 
                                              index = Xt.index, 
                                              name = series_name)
        # Format output to return:
        args = X, y, Xt, yt, model_object, transform, plot, 'knn'
        output_dict = {'Model': 'KNN',
                       'K (hyperparameter)': K, 
                       **self._model_diagnostics(*args),
                       'Nearest neighbours to test obs': nearest_neighbours_series,
                       'Training vs test analysis': self._train_test_compare()}
        output = pd.Series(output_dict, name='Value')
        return output

    def run(self, 
            model, 
            transform=None, 
            plot=True, 
            gamma=None, 
            hyperparams=None):
        if model == 'reg':
            out = self.penalised_regression(gamma, transform, plot, hyperparams)
        if model == 'rforest':
            out = self.rforest(transform, plot, hyperparams)
        if model == 'knn':
            out = self.knn(transform, plot, hyperparams)
        if isinstance(model, list):
            if model[0] == 'stacking':
                out = None # to-do!
        return out



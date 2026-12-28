"""Flat-layout stand-in for the mglearn package: ``import mglearn`` keeps working."""
import importlib
import sys

__version__ = "0.6.0"
__path__ = []  # lets "from mglearn.x import y" resolve

_MODULES = ['datasets', 'plot_helpers', 'tools', 'automl', 'cli', 'easy', 'explore', 'forecast', 'make_blobs', 'plot3d', 'plot_2d_separator', 'plot_agglomerative', 'plot_animal_tree', 'plot_cross_validation', 'plot_dbscan', 'plot_decomposition', 'plot_grid_search', 'plot_improper_preprocessing', 'plot_interactive_tree', 'plot_kmeans', 'plot_kneighbors_regularization', 'plot_knn_classification', 'plot_knn_regression', 'plot_linear_regression', 'plot_linear_svc_regularization', 'plot_metrics', 'plot_nmf', 'plot_nn_graphs', 'plot_pca', 'plot_rbf_svm_parameters', 'plot_ridge', 'plot_scaling', 'plot_tree_nonmonotonous', 'textml', 'webapp', 'plots']
for _name in _MODULES:
    _module = importlib.import_module("mg_" + _name)
    globals()[_name] = _module
    sys.modules["mglearn." + _name] = _module

cm2, cm3, ReBl = plot_helpers.cm2, plot_helpers.cm3, plot_helpers.ReBl
discrete_scatter = tools.discrete_scatter

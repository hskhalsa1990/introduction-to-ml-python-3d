from mg_plot_linear_svc_regularization import plot_linear_svc_regularization
from mg_plot_interactive_tree import plot_tree_progressive, plot_tree_partition
from mg_plot_animal_tree import plot_animal_tree
from mg_plot_rbf_svm_parameters import plot_svm
from mg_plot_knn_regression import plot_knn_regression
from mg_plot_knn_classification import plot_knn_classification
from mg_plot_2d_separator import plot_2d_classification, plot_2d_separator
from mg_plot_nn_graphs import (plot_logistic_regression_graph,
                             plot_single_hidden_layer_graph,
                             plot_two_hidden_layer_graph)
from mg_plot_linear_regression import plot_linear_regression_wave
from mg_plot_tree_nonmonotonous import plot_tree_not_monotone
from mg_plot_scaling import plot_scaling
from mg_plot_pca import plot_pca_illustration, plot_pca_whitening, plot_pca_faces
from mg_plot_decomposition import plot_decomposition
from mg_plot_nmf import plot_nmf_illustration, plot_nmf_faces
from mg_plot_helpers import cm2, cm3
from mg_plot_agglomerative import plot_agglomerative, plot_agglomerative_algorithm
from mg_plot_kmeans import plot_kmeans_algorithm, plot_kmeans_boundaries, plot_kmeans_faces
from mg_plot_improper_preprocessing import plot_improper_processing, plot_proper_processing
from mg_plot_cross_validation import (plot_threefold_split, plot_group_kfold,
                                    plot_shuffle_split, plot_cross_validation,
                                    plot_stratified_cross_validation)

from mg_plot_grid_search import plot_grid_search_overview, plot_cross_val_selection
from mg_plot_metrics import (plot_confusion_matrix_illustration,
                           plot_binary_confusion_matrix,
                           plot_decision_threshold)
from mg_plot_dbscan import plot_dbscan
from mg_plot_ridge import plot_ridge_n_samples
from mg_plot_kneighbors_regularization import plot_kneighbors_regularization

__all__ = ['plot_linear_svc_regularization',
           "plot_animal_tree", "plot_tree_progressive",
           'plot_tree_partition', 'plot_svm',
           'plot_knn_regression',
           'plot_logistic_regression_graph',
           'plot_single_hidden_layer_graph',
           'plot_two_hidden_layer_graph',
           'plot_2d_classification',
           'plot_2d_separator',
           'plot_knn_classification',
           'plot_linear_regression_wave',
           'plot_tree_not_monotone',
           'plot_scaling',
           'plot_pca_illustration',
           'plot_pca_faces',
           'plot_pca_whitening',
           'plot_decomposition',
           'plot_nmf_illustration',
           'plot_nmf_faces',
           'plot_agglomerative',
           'plot_agglomerative_algorithm',
           'plot_kmeans_boundaries',
           'plot_kmeans_algorithm',
           'plot_kmeans_faces',
           'cm3', 'cm2', 'plot_improper_processing', 'plot_proper_processing',
           'plot_group_kfold',
           'plot_shuffle_split',
           'plot_stratified_cross_validation',
           'plot_threefold_split',
           'plot_cross_validation',
           'plot_grid_search_overview',
           'plot_cross_val_selection',
           'plot_confusion_matrix_illustration',
           'plot_binary_confusion_matrix',
           'plot_decision_threshold',
           'plot_dbscan',
           'plot_ridge_n_samples',
           'plot_kneighbors_regularization'
           ]

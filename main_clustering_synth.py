"main for stratification"
import os
import pandas as pd
import numpy as np
import stratification as stratification
import time
import csv
from joblib import Parallel, delayed
from multiprocessing import cpu_count

def loopclustering(algo,distance,max_classes,cluster_selection_list,path_ris,data,count_run,linkage_HC,criterion_HC,threshold_variance,icanomp,kpcanomp,w_max,g,epsilon_EDR,epsilon_LCSS,fuzzy_parameter,t_d,p):
    print(distance)
    filename_time = path_ris + '/synt_time_' +' _' + algo + '_' + distance +  '.csv'
    aux_time = []   
    for cluster_selection in cluster_selection_list:
        for it in np.arange(count_run):
            print(it)
            file_output = path_ris + '/synt_' +  algo + '_' + distance + '_' + cluster_selection + '_iter_' + str(it) 
            t = time.time()
            clusters = stratification.Clustering(data=data, algo=algo, distance_str = distance, method_HC = linkage_HC, criterion_HC = criterion_HC, method_KM = cluster_selection, threshold_variance=threshold_variance, w_max = w_max, g = g, epsilon_EDR = epsilon_EDR, epsilon_LCSS = epsilon_LCSS, fuzzy_parameter = fuzzy_parameter, threshold_dendrogram = t_d, max_classes = max_classes, p_minkowski = p, ica_ncomp=icanomp, kpca_ncomp=kpcanomp) 
            centroids = stratification.ClusterCentroids(data, clusters)
            comp_time = [algo, distance, it, str(time.time()-t)]
            with open(file_output + '_cluster.csv','w') as out:
                csv_out = csv.writer(out, delimiter=',')
                for row in np.arange(len(clusters[1])):
                    aux_array = np.array(clusters[1][row])
                    csv_out.writerow(aux_array)
            np.savetxt(file_output + '_centroids.csv', centroids, delimiter=",")
            aux_time.append(comp_time)
    aux_time = pd.DataFrame(aux_time)
    aux_time.to_csv(filename_time, index=False) 

max_classes = list(range(3,7))
path_ = './ris_synth/'
path_ris = path_ + 'ris_synt_400_numclust_' +  str(max_classes)
try:
    os.makedirs(path_ris, exist_ok=True)
except OSError as error:
    print("Directory '%s' already exists")

data = pd.read_csv(path_ +'data400.csv',header=None)
data = np.array(data)

#paramenter Minkowski
p = 2
#parameter WDTW diatance
w_max = 2
g = 0.25

#fuzzy parameter
fuzzy_parameter = 1.7

#dendrogram
t_d = 0.75
#criterion_HC
criterion_HC = 'distance'
#linkage method for HC
linkage_HC = 'complete'


#PCA variance
threshold_variance = 0.9
#ICA components
icanomp = 10
#kernelPCA components
kpcanomp = 10

#EDR and LCSS epsilon
epsilon_EDR = np.std(data)/2
epsilon_LCSS = np.std(data)/2


algo_list = ["KM","FCM","PCA&KM","PCA&FCM","ICA&KM","ICA&FCM","kernelPCA&KM","kernelPCA&FCM"]

distance_list = ["m","rho_2","sts","edr","lcss","dtw","ddtw","wdtw","wddtw",]#["m","rho_2","sts","edr","lcss","dtw","ddtw","wdtw","wddtw"]
cluster_selection_list = ["silhouette"]



for algo in algo_list:
    if "HC" in algo:
        count_run = 1
    else:
        count_run = 10

    ris = Parallel(n_jobs=1, prefer="threads")(delayed(loopclustering)(algo,distance,max_classes,cluster_selection_list,path_ris,data,count_run,linkage_HC,criterion_HC,threshold_variance,icanomp,kpcanomp,w_max,g,epsilon_EDR,epsilon_LCSS,fuzzy_parameter,t_d,p)
                                            for distance in distance_list)

  


    
    
    
    
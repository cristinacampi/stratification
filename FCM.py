"fuzzy c-means"
import pandas as pd # reading all required header files
import numpy as np
import random
import math


def InitializeMembershipMatrix(n_points, n_classes): 
    membership_mat = []
    for i in range(n_points):
        random_num_list = [random.random() for i in range(n_classes)]
        summation = sum(random_num_list)
        temp_list = [x/summation for x in random_num_list]
        
        flag = temp_list.index(max(temp_list))
        for j in range(0,len(temp_list)):
            if(j == flag):
                temp_list[j] = 1
            else:
                temp_list[j] = 0
        
        membership_mat.append(temp_list)
    return membership_mat

def CalculateClusterCenter(data, membership_mat, n_points, n_classes, fuzzy_parameter): 
    cluster_mem_val = list(zip(*membership_mat))
    cluster_centers = []
    for j in range(n_classes):
        x = list(cluster_mem_val[j])
        xraised = [p ** fuzzy_parameter for p in x]
        denominator = sum(xraised)
        temp_num = []
        for i in range(n_points):
            data_point = list(data[i]) #list(df.iloc[i])
            prod = [xraised[i] * val for val in data_point]
            temp_num.append(prod)
        numerator = map(sum, list(zip(*temp_num)))
        center = [z/denominator for z in numerator]
        cluster_centers.append(center)
    return cluster_centers

def UpdateMembershipValue(data, membership_mat, n_points, n_classes, fuzzy_parameter, cluster_centers, metric): # Updating the membership value
    p = float(2/(fuzzy_parameter-1))
    for i in range(n_points):
        x = list(data[i]) #list(df.iloc[i])
        distances = []
        for k in range(n_classes):
            try:
                d = metric(x, cluster_centers[k])
            except:
                d = 0
            distances.append(d)
        idx = np.where(np.array(distances)==0)[0]
        if len(idx)==0:
            #distances = [np.linalg.norm(np.array(list(map(operator.sub, x, cluster_centers[j])))) for j in range(n_classes)] #TODO: modify distance
            for j in range(n_classes):
                den = sum([math.pow(float(distances[j]/distances[c]), p) for c in range(n_classes)])
                membership_mat[i][j] = float(1/den)  
        else :
            for j in range(n_classes):   
                membership_mat[i][j] = 0 
            membership_mat[i][idx[0]] = 1
    return membership_mat

def GetClusters(membership_mat, n_points): # getting the clusters
    cluster_labels = list()
    for i in range(n_points):
        max_val, idx = max((val, idx) for (idx, val) in enumerate(membership_mat[i]))
        cluster_labels.append(idx)
    return cluster_labels

def FuzzyCMeansClustering(data, n_points, n_classes, centers, fuzzy_parameter, max_iter, metric):
    # Membership Matrix
    membership_mat = InitializeMembershipMatrix(n_points, n_classes)
    curr = 0
    acc=[]
    cent_temp = centers
    while curr < max_iter:
        if(curr == 0):
            cluster_centers = cent_temp
            '''
            print("Cluster Centers:")
            print(np.array(cluster_centers))
            '''
        else:
            cluster_centers = CalculateClusterCenter(data, membership_mat, n_points, n_classes, fuzzy_parameter)
        membership_mat = UpdateMembershipValue(data, membership_mat, n_points, n_classes, fuzzy_parameter, cluster_centers, metric)
        cluster_labels = GetClusters(membership_mat, n_points)
        acc.append(cluster_labels)
        curr += 1
    '''
    print("---------------------------")
    print("Membership Matrix:")
    print(np.array(membership_mat))
    '''
    return cluster_labels, cluster_centers, acc, membership_mat

def FCM(data, n_classes, centers, fuzzy_parameter, max_iter, metric):

    #number of data points
    n_points = len(data)
    labels, centers, acc, membership_mat = FuzzyCMeansClustering(data, n_points, n_classes, centers, fuzzy_parameter, max_iter, metric)
    clusters = []
    labels = np.array(labels)
    for i in range(n_classes):
        indexes = np.where(labels==i)[0]
        clusters.append(indexes)

    return clusters, centers, membership_mat
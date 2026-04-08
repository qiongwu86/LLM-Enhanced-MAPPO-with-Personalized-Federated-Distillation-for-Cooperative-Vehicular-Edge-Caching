import numpy as np
import math
import time
import random
from dataset_processing import sampling
from options import args_parser
from collections import Counter
from itertools import chain
from data_set import convert
from utils import count_top_items
from sklearn.metrics.pairwise import cosine_similarity

def get_user_cluster(user_id, user_movie, user_movie_cos):
    # 余弦相似度
    user_prob = np.zeros((user_movie.shape[0], 2))
    user_prob[:, 0] = user_movie[:, 0]
    # print(user_movie[:, 0] == user_id) ：[ True False False False False False False False False False False]
    user_prob[:, 1] = cosine_similarity(user_movie_cos, user_movie_cos[user_movie[:, 0] == user_id]).T
    user_prob = user_prob[np.lexsort(-user_prob.T), :]
    user_sim = user_prob[0:20, 0] if user_prob.shape[0] >= 20 else user_prob[0:, 0]
    user_sim = user_sim.astype(np.uint16)
    return user_sim


def get_user_recommend(user_sim, test_dataset, top_k=20):
    watch_history = []
    for i in user_sim:
        movies_in_user = test_dataset[:, 1][test_dataset[:, 0] == i].astype(np.uint16)
        watch_history.append(list(movies_in_user))
    finallist = count_top_items(top_k, watch_history)
    return finallist


def recommend(user_movie, test_dataset, weights, top_k_per_user=20):
    # 计算user_movie_cos
    weights = np.array(weights)
    user_movie_cos = np.zeros((user_movie.shape[0], weights.shape[0] + 3))
    user_movie_cos[:, [-3, -2, -1]] = user_movie[:, [-3, -2, -1]]
    # print('np.dot')
    # print(time.time())
    "user_movie[:, 1:-3](用户数*1682): 中间1682个电影的评分"
    "weights.T : 1682 * 100"
    "np.dot(user_movie[:, 1:-3], weights.T)"
    user_movie_cos[:, 0:-3] = np.dot(user_movie[:, 1:-3], weights.T)

    user_in_dataset = test_dataset[:, 0].astype(np.uint16)
    count = Counter(user_in_dataset)
    all_list = []
    request_times = sorted(count.values())
    active_times = request_times[int(len(request_times)/3*2)]
    for (user_id, times) in count.items():
        if times > active_times:
            user_sim = get_user_cluster(user_id, user_movie, user_movie_cos)
            finallist = get_user_recommend(user_sim, test_dataset, top_k=top_k_per_user)
            all_list.append(list(finallist))
    return all_list


def Oracle_recommend(test_dataset, cachesize):
    movie_in_dataset = test_dataset[:, 1].astype(np.uint16)
    count = Counter(movie_in_dataset)
    recommend_list = np.array(count.most_common(cachesize))[:, 0]
    return recommend_list


def Greedy_recommend(test_dataset, cachesize, e, movie_id_max):

    if random.random() <= e:
        recommend_list = np.random.choice(range(1, movie_id_max + 1), cachesize, replace=False)
    else:
        recommend_list = Oracle_recommend(test_dataset, cachesize)

    return recommend_list


if __name__ == '__main__':
    start_time = time.time()
    args = args_parser()
    sample, users_group_train, users_group_test = sampling(args)
    weights = np.ones((100, max(sample['movie_id'])))
    client_0 = np.array(sample.iloc[users_group_test[0], :])
    user_movie_0 = convert(client_0, max(sample['movie_id']))
    print('convert over\n')
    recommend_movies = recommend(user_movie_0, client_0, weights)
    print('\n Total Run Time: {0:0.4f}'.format(time.time() - start_time))

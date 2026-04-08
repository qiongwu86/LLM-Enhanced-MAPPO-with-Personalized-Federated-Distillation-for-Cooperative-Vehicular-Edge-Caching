import numpy as np
import random
from utils import count_top_items
from options import args_parser
from dataset_processing import sampling
from local_update import cache_hit_ratio
from itertools import chain
from collections import Counter
import matplotlib.pyplot as plt


def thompson_sampling(args, data_set, test_dataset, cachesize):
    movie_in_dataset = np.unique(data_set[:, 1].astype(np.uint16))
    beta_hits_losses = np.ones((max(movie_in_dataset), 2))

    if len(test_dataset.shape) > 1:
        movies_request = test_dataset[:, 1]
    else:
        movies_request = test_dataset

    from collections import Counter
    count = Counter(movies_request)

    for movie_id in movie_in_dataset:
        if movie_id in count.keys():
            beta_hits_losses[movie_id - 1, 0] += count[movie_id]
        else:
            beta_hits_losses[movie_id - 1, 1] += 1

    import random
    prob_movies = []
    for movie_id in movie_in_dataset:
        prob_movies.append([movie_id, random.betavariate(beta_hits_losses[movie_id - 1, 0],
                                                         beta_hits_losses[movie_id - 1, 1])])

    prob_movies.sort(key=lambda x: x[1], reverse=True)
    recommend_movies = [int(prob_movies[i][0]) for i in range(cachesize)]

    return recommend_movies

if __name__ == '__main__':
    args = args_parser()
    sample, users_group_train, users_group_test = sampling(args)
    data_set = np.array(sample)
    test_dataset_idxs = []
    for idx in range(args.clients_num):
        test_dataset_idxs.append(users_group_test[idx])
    test_dataset_idxs = list(chain.from_iterable(test_dataset_idxs))
    test_dataset = data_set[test_dataset_idxs]

    # cachesize = 400
    # # Thompson Sampling
    # TS_recommend_movies, beta_hits_losses = thompson_sampling(args, data_set, test_dataset, cachesize)
    # TS_cache_efficiency = cache_hit_ratio(test_dataset, TS_recommend_movies)

    cachesize = args.cachesize
    TS_recommend_movies = dict([(k, []) for k in cachesize])
    TS_cache_efficiency = np.zeros(len(cachesize))
    for i in range(len(cachesize)):
        c = cachesize[i]
        # Thompson Sampling
        TS_recommend_movies[c] = thompson_sampling(args, data_set, test_dataset, c)
        TS_cache_efficiency[i] = cache_hit_ratio(test_dataset, TS_recommend_movies[c])
    plt.figure(figsize=(6, 6))
    plt.xlim(50 - 5, 400 + 5)
    plt.ylim(0, 90)
    plt.xlabel('Cache Size')
    plt.ylabel('Cache Efficiency')
    plt.title('Cache Size vs Cache Efficiency')
    # Thompson Sampling
    plt.plot(cachesize, TS_cache_efficiency, color='purple', linewidth=1.5, linestyle='-', label='Thompson Sampling')
    plt.scatter(cachesize, TS_cache_efficiency, s=50, marker='x', color='purple')
    plt.legend()
    plt.show()

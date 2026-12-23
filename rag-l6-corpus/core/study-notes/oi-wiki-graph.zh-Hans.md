# 竞赛图论复习笔记

独立整理的学习笔记，附 OI Wiki 原文链接。

## 怎样选择最短路算法

如果每步的代价相同，可以按层做 BFS。边权只有 0 和 1 时，可以用双端队列维持处理顺序。距离得到改善后，沿权值为 0 的边到达的点放到队首，沿权值为 1 的边到达的点放到队尾。一般的非负权单源最短路可用 Dijkstra。 [最短路](https://github.com/OI-wiki/OI-wiki/blob/c0dcc577588e6229d72010f5a70e2fbb5b4000e7/docs/graph/shortest-path.md#L601) · [双端队列 BFS](https://github.com/OI-wiki/OI-wiki/blob/c0dcc577588e6229d72010f5a70e2fbb5b4000e7/docs/graph/bfs.md#L151-L165)

## 最小生成树与并查集

Kruskal 按权值排序。如果一条边连接两个不同的连通分量，就选择这条边，并将两个分量合并。并查集能快速回答两点是否属于同一分量，也能执行合并。 [最小生成树](https://github.com/OI-wiki/OI-wiki/blob/c0dcc577588e6229d72010f5a70e2fbb5b4000e7/docs/graph/mst.md#L14-L22) · [并查集](https://github.com/OI-wiki/OI-wiki/blob/c0dcc577588e6229d72010f5a70e2fbb5b4000e7/docs/ds/dsu.md)

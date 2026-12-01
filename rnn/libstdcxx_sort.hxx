#ifndef EXAMM_LIBSTDCXX_SORT_HXX
#define EXAMM_LIBSTDCXX_SORT_HXX

#include <cstdint>
#include <utility>
#include <vector>

/**
 * The element order produced by GNU libstdc++'s std::sort (introsort: median-of-three quicksort down to runs of 16,
 * heapsort when the recursion is too deep, then insertion sort), reimplemented so that it gives the same order on
 * every platform. std::sort is not stable and other standard libraries (e.g. libc++ on macOS) order equal elements
 * differently. Genome files written by EXAMM on Linux before the node-order fix were reordered by libstdc++'s
 * std::sort, so replaying that reordering (RNN_Genome::repair_node_order) must use this algorithm, not the local one.
 * Only the comparisons matter, so the result is identical to libstdc++ for any element type and comparison.
 */
namespace libstdcxx_sort_detail {
const std::ptrdiff_t threshold = 16;

template <typename T, typename Less>
void move_median_to_first(
    std::vector<T>& v, std::ptrdiff_t result, std::ptrdiff_t a, std::ptrdiff_t b, std::ptrdiff_t c, Less& less
) {
    if (less(v[a], v[b])) {
        if (less(v[b], v[c])) {
            std::swap(v[result], v[b]);
        } else if (less(v[a], v[c])) {
            std::swap(v[result], v[c]);
        } else {
            std::swap(v[result], v[a]);
        }
    } else if (less(v[a], v[c])) {
        std::swap(v[result], v[a]);
    } else if (less(v[b], v[c])) {
        std::swap(v[result], v[c]);
    } else {
        std::swap(v[result], v[b]);
    }
}

template <typename T, typename Less>
std::ptrdiff_t unguarded_partition(
    std::vector<T>& v, std::ptrdiff_t first, std::ptrdiff_t last, std::ptrdiff_t pivot, Less& less
) {
    while (true) {
        while (less(v[first], v[pivot])) {
            ++first;
        }
        --last;
        while (less(v[pivot], v[last])) {
            --last;
        }
        if (!(first < last)) {
            return first;
        }
        std::swap(v[first], v[last]);
        ++first;
    }
}

template <typename T, typename Less>
void push_heap(std::vector<T>& v, std::ptrdiff_t first, std::ptrdiff_t hole, std::ptrdiff_t top, T value, Less& less) {
    std::ptrdiff_t parent = (hole - 1) / 2;
    while (hole > top && less(v[first + parent], value)) {
        v[first + hole] = std::move(v[first + parent]);
        hole = parent;
        parent = (hole - 1) / 2;
    }
    v[first + hole] = std::move(value);
}

template <typename T, typename Less>
void adjust_heap(
    std::vector<T>& v, std::ptrdiff_t first, std::ptrdiff_t hole, std::ptrdiff_t len, T value, Less& less
) {
    const std::ptrdiff_t top = hole;
    std::ptrdiff_t second = hole;
    while (second < (len - 1) / 2) {
        second = 2 * (second + 1);
        if (less(v[first + second], v[first + (second - 1)])) {
            second--;
        }
        v[first + hole] = std::move(v[first + second]);
        hole = second;
    }
    if ((len & 1) == 0 && second == (len - 2) / 2) {
        second = 2 * (second + 1);
        v[first + hole] = std::move(v[first + (second - 1)]);
        hole = second - 1;
    }
    push_heap(v, first, hole, top, std::move(value), less);
}

template <typename T, typename Less>
void heap_sort(std::vector<T>& v, std::ptrdiff_t first, std::ptrdiff_t last, Less& less) {
    std::ptrdiff_t len = last - first;
    if (len >= 2) {  // make_heap
        std::ptrdiff_t parent = (len - 2) / 2;
        while (true) {
            T value = std::move(v[first + parent]);
            adjust_heap(v, first, parent, len, std::move(value), less);
            if (parent == 0) {
                break;
            }
            parent--;
        }
    }
    while (last - first > 1) {  // sort_heap: pop_heap(first, last - 1, last - 1)
        --last;
        T value = std::move(v[last]);
        v[last] = std::move(v[first]);
        adjust_heap(v, first, 0, last - first, std::move(value), less);
    }
}

template <typename T, typename Less>
void introsort_loop(
    std::vector<T>& v, std::ptrdiff_t first, std::ptrdiff_t last, std::ptrdiff_t depth_limit, Less& less
) {
    while (last - first > threshold) {
        if (depth_limit == 0) {
            heap_sort(v, first, last, less);  // std::__partial_sort(first, last, last)
            return;
        }
        --depth_limit;
        std::ptrdiff_t mid = first + (last - first) / 2;
        move_median_to_first(v, first, first + 1, mid, last - 1, less);
        std::ptrdiff_t cut = unguarded_partition(v, first + 1, last, first, less);
        introsort_loop(v, cut, last, depth_limit, less);
        last = cut;
    }
}

template <typename T, typename Less>
void unguarded_linear_insert(std::vector<T>& v, std::ptrdiff_t last, Less& less) {
    T value = std::move(v[last]);
    std::ptrdiff_t next = last - 1;
    while (less(value, v[next])) {
        v[last] = std::move(v[next]);
        last = next;
        --next;
    }
    v[last] = std::move(value);
}

template <typename T, typename Less>
void insertion_sort(std::vector<T>& v, std::ptrdiff_t first, std::ptrdiff_t last, Less& less) {
    if (first == last) {
        return;
    }
    for (std::ptrdiff_t i = first + 1; i != last; ++i) {
        if (less(v[i], v[first])) {
            T value = std::move(v[i]);
            for (std::ptrdiff_t j = i; j > first; --j) {  // move_backward(first, i, i + 1)
                v[j] = std::move(v[j - 1]);
            }
            v[first] = std::move(value);
        } else {
            unguarded_linear_insert(v, i, less);
        }
    }
}
}  // namespace libstdcxx_sort_detail

template <typename T, typename Less>
void libstdcxx_sort(std::vector<T>& v, Less less) {
    using namespace libstdcxx_sort_detail;
    std::ptrdiff_t n = (std::ptrdiff_t) v.size();
    if (n == 0) {
        return;
    }
    std::ptrdiff_t lg = 0;
    while ((std::ptrdiff_t(1) << (lg + 1)) <= n) {
        lg++;
    }
    introsort_loop(v, 0, n, 2 * lg, less);
    if (n > threshold) {  // final insertion sort
        insertion_sort(v, 0, threshold, less);
        for (std::ptrdiff_t i = threshold; i != n; ++i) {
            unguarded_linear_insert(v, i, less);
        }
    } else {
        insertion_sort(v, 0, n, less);
    }
}

#endif

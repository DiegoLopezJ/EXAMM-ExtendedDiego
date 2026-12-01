// Node order and weights stay together (copy, re-sort, save, reload), and genome files written by the old code, whose
// nodes were re-sorted without their weights, are repaired by RNN_Genome::repair_node_order.
// Exits with status 1 if any check fails.
#include <sys/stat.h>

#include <cstdio>
#include <random>

#include "common/log.hxx"
#include "rnn/generate_nn.hxx"
#include "rnn/rnn_genome.hxx"
#include "weights/weight_rules.hxx"
using namespace std;
typedef vector<vector<vector<double>>> VVV;
int main(int argc, char** argv) {
    vector<string> args(argv, argv + argc);
    args.insert(
        args.end(), {"--output_directory", "./test_genome_node_order_output", "--std_message_level", "ERROR",
                     "--file_message_level", "NONE"}
    );
    mkdir("./test_genome_node_order_output", 0755);
    Log::initialize(args);
    Log::set_id("main");
    WeightRules* wr = new WeightRules();
    wr->initialize_from_args(args);
    std::mt19937 g(3);
    std::uniform_real_distribution<double> u(-1, 1);
    VVV vin(2, vector<vector<double>>(3, vector<double>(60))), vout(2, vector<vector<double>>(1, vector<double>(60)));
    for (auto& s : vin) {
        for (auto& r : s) {
            for (auto& v : r) {
                v = u(g);
            }
        }
    }
    for (auto& s : vout) {
        for (auto& v : s[0]) {
            v = u(g);
        }
    }
    int fails = 0;
    for (int hidden : {4, 10, 20, 40}) {
        RNN_Genome* gen = create_lstm(vector<string>{"a", "b", "c"}, 2, hidden, vector<string>{"y"}, 2, wr);
        gen->set_stochastic(false);
        vector<double> w(gen->get_number_weights());
        for (auto& v : w) {
            v = u(g);
        }
        gen->set_initial_parameters(w);
        gen->set_best_parameters(w);
        gen->set_weights(w);
        double mse = gen->get_mse(w, vin, vout);
        gen->set_validation_scores(mse, 0, 0);
        // 1. forward fix: copy, write_equations-style resort, save and reload keep the network
        RNN_Genome* c = gen->copy();
        c->sort_nodes_by_depth();
        char* b;
        int32_t l;
        c->write_to_array(&b, l);
        RNN_Genome* r = new RNN_Genome(b, l);
        double after = r->get_mse(r->get_best_parameters(), vin, vout);
        bool ok1 = after == mse;
        fails += !ok1;
        printf(
            "%3d nodes | copy+resort+save+reload: %s (%.12f vs %.12f)\n", gen->get_node_count(),
            ok1 ? "same network" : "CHANGED", after, mse
        );
        // 2. repair of an old-style file: nodes re-sorted k times without moving the weights
        for (int k : {1, 2, 3, 12, 40}) {
            RNN_Genome* old = gen->copy();         // aligned (fixed copy)
            old->reorder_nodes_like_old_examm(k);  // the old bug
            char* b2;
            int32_t l2;
            old->write_to_array(&b2, l2);
            RNN_Genome* f = new RNN_Genome(b2, l2);
            double broken = f->get_mse(f->get_best_parameters(), vin, vout), found = 0;
            int32_t kk = f->repair_node_order(vin, vout, 1000, 1e-9, found);
            double repaired = f->get_mse(f->get_best_parameters(), vin, vout);
            bool ok2 = kk >= 0 && repaired == mse;
            fails += !ok2;
            printf(
                "            old file, %d sort(s): loaded %.6f -> repair k=%d -> %.12f %s\n", k, broken, kk, repaired,
                ok2 ? "OK" : "FAILED"
            );
        }
    }
    printf(fails ? "SOME FAILED\n" : "ALL PASSED\n");
    return fails != 0;
}

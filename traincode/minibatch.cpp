#include <iostream>
#include <random>
#include <algorithm>
#include <ctime>
using namespace std;

const int SIZE = 200;
const double learning_rate = 0.1;
const int steps = 100;
const int batch_size = 16;

void normalize(double* x, int n, double& min_out, double& max_out) {
    double min = x[0], max = x[0];
    for (int i = 1; i < n; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
    }
    min_out = min;
    max_out = max;

    if (max == min) {
        for (int i = 0; i < n; i++) x[i] = 0.0;
    } else {
        for (int i = 0; i < n; i++) {
            x[i] = (x[i] - min) / (max - min);
        }
    }
}
void denormalizeWeights(
    double w1, double w2, double b,
    double x1_min, double x1_max,
    double x2_min, double x2_max,
    double y_min, double y_max,
    double& w1_final, double& w2_final, double& b_final
) {
    double y_range  = y_max - y_min;
    double x1_range = x1_max - x1_min;
    double x2_range = x2_max - x2_min;

    w1_final = w1 * y_range / x1_range;
    w2_final = w2 * y_range / x2_range;
    b_final  = b * y_range + y_min - w1_final * x1_min - w2_final * x2_min;
}
//minibatch gradient descent
void minibatch_gradient_descent(double* x1, double* x2, double* y, int n, double& w1, double& w2, double& b) {
    for (int j = 0; j < steps; j++) {
        int indices[SIZE];
        for (int i = 0; i < n; i++) indices[i] = i;
        for (int i = n - 1; i > 0; --i) {
            int k = rand() % (i + 1);
            int temp = indices[i];
            indices[i] = indices[k];
            indices[k] = temp;
        } // shuffle
        for (int i = 0; i < n; i += batch_size) {
            double dw1 = 0, dw2 = 0, db = 0;
            for (int k = 0; k < batch_size; k++) {
                int idx = indices[(i + k) % n];
                double y_hat = w1 * x1[idx] + w2 * x2[idx] + b;
                dw1 += (y_hat - y[idx]) * x1[idx];
                dw2 += (y_hat - y[idx]) * x2[idx];
                db  += y_hat - y[idx];
            }
            dw1 /= batch_size;
            dw2 /= batch_size;
            db  /= batch_size;
            w1 -= learning_rate * dw1;
            w2 -= learning_rate * dw2;
            b  -= learning_rate * db;
        }
    }
}

int main() {
    srand(time(0));
    double x1[SIZE] = {
        25, 30, 47, 32, 43, 51, 28, 33, 37, 39,
        29, 47, 54, 51, 44, 41, 58, 23, 44, 37,
        50, 36, 29, 42, 40, 44, 32, 32, 45, 57,
        45, 24, 43, 23, 45, 51, 59, 23, 42, 54,
        33, 43, 46, 48, 49, 37, 36, 24, 58, 28,
        42, 30, 39, 25, 46, 35, 30, 47, 23, 41,
        49, 28, 29, 56, 35, 38, 57, 25, 23, 27,
        25, 50, 39, 47, 55, 31, 57, 35, 52, 36,
        29, 35, 44, 42, 37, 39, 45, 47, 46, 50,
        36, 22, 46, 28, 30, 45, 22, 29, 45, 32,
        38, 29, 56, 56, 54, 26, 49, 28, 30, 29,
        33, 55, 54, 44, 45, 58, 56, 43, 48, 56,
        22, 56, 58, 35, 24, 22, 26, 47, 35, 48,
        30, 36, 36, 47, 34, 53, 53, 25, 51, 58,
        44, 36, 50, 57, 34, 53, 28, 43, 49, 23,
        27, 49, 49, 41, 51, 32, 49, 46, 54, 22,
        48, 34, 24, 27, 29, 48, 30, 58, 54, 45,
        36, 53, 53, 45, 33, 23, 24, 58, 38, 23,
        23, 49, 44, 58, 53, 54, 22, 40, 23, 47,
        53, 27, 53, 25, 32, 38, 59, 45, 26, 55
    };

    double x2[SIZE] = {
        1, 3, 2, 5, 10, 7, 5, 4, 5, 8,
        1, 9, 5, 4, 12, 6, 17, 1, 9, 10,
        20, 11, 0, 8, 20, 16, 1, 2, 20, 20,
        20, 1, 12, 0, 20, 20, 20, 1, 8, 20,
        10, 17, 20, 20, 20, 10, 10, 3, 20, 8,
        12, 0, 11, 0, 20, 9, 0, 14, 0, 19,
        20, 0, 0, 20, 12, 7, 20, 4, 3, 0,
        0, 20, 15, 17, 20, 3, 20, 13, 20, 14,
        6, 8, 19, 15, 17, 12, 20, 17, 20, 20,
        13, 0, 19, 5, 0, 20, 0, 1, 20, 4,
        6, 8, 20, 20, 20, 1, 20, 0, 2, 6,
        13, 20, 20, 11, 20, 20, 20, 16, 20, 20,
        2, 20, 20, 5, 2, 0, 0, 20, 2, 15,
        5, 11, 4, 20, 9, 20, 20, 0, 20, 20,
        11, 16, 19, 20, 14, 20, 0, 11, 20, 0,
        5, 20, 20, 10, 20, 0, 17, 13, 20, 0,
        20, 3, 0, 3, 2, 16, 10, 20, 20, 11,
        14, 20, 20, 20, 0, 0, 0, 20, 18, 1,
        2, 20, 15, 20, 20, 20, 0, 13, 0, 20,
        20, 0, 20, 0, 11, 4, 20, 16, 5, 20
    };

    double y[SIZE] = {
        30450, 35670, 31580, 40130, 47830, 41630, 41340, 37650, 40250, 45150,
        27840, 46110, 36720, 34800, 51300, 38900, 63600, 30870, 44190, 48700,
        62784, 49175, 35841, 51596, 62801, 57806, 34537, 40986, 61341, 70516,
        61955, 30524, 56125, 31450, 63631, 67280, 70615, 31868, 49847, 68495,
        46201, 56471, 61166, 66211, 66429, 51419, 47774, 33982, 66853, 43146,
        53736, 35769, 48074, 32761, 61148, 45215, 36777, 59433, 32354, 61673,
        63991, 33660, 34624, 70691, 49551, 43004, 70722, 38815, 36369, 31376,
        30491, 66142, 55864, 61965, 65135, 40725, 67193, 49182, 67752, 49119,
        38330, 48406, 61675, 58177, 53869, 49240, 59616, 63449, 62838, 63150,
        49931, 29012, 60664, 37081, 36729, 60012, 30849, 37715, 64737, 37559,
        45672, 44083, 69992, 68343, 69308, 35070, 66299, 32470, 34580, 39794,
        49647, 68749, 65679, 53506, 64592, 68744, 68356, 58545, 62243, 70188,
        33118, 70104, 68141, 45369, 36053, 31059, 34548, 65823, 39459, 58265,
        39479, 50646, 40635, 65908, 44757, 67952, 65570, 35381, 68377, 68849,
        53251, 54730, 63489, 67131, 50816, 64515, 32348, 54111, 64587, 31339,
        35835, 67378, 66092, 48395, 66046, 33851, 60187, 54931, 67746, 30427,
        62568, 41000, 34052, 36238, 36998, 62732, 47387, 71536, 69287, 54413,
        50066, 67880, 65944, 63607, 39226, 31873, 32969, 68546, 54753, 31582,
        33274, 64396, 58185, 66775, 65125, 67069, 28417, 50114, 29116, 64474,
        66767, 31325, 69245, 31016, 47146, 40412, 67228, 58848, 37808, 65175
    };

    double x1_min, x1_max, x2_min, x2_max, y_min, y_max;
    double w1_final, w2_final, b_final;
    normalize(x1, SIZE, x1_min, x1_max);
    normalize(x2, SIZE, x2_min, x2_max);
    normalize(y, SIZE, y_min, y_max);

    double w1 = 0, w2 = 0, b = 0;
    minibatch_gradient_descent(x1, x2, y, SIZE, w1, w2, b);

    denormalizeWeights(w1, w2, b, x1_min, x1_max, x2_min, x2_max, y_min, y_max, w1_final, w2_final, b_final);

    cout << "Ket qua:\n";
    cout << "w1_final = " << w1_final << endl;
    cout << "w2_final = " << w2_final << endl;
    cout << "b_final  = " << b_final  << endl;

    return 0;
}

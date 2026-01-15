#include <iostream>
#include <fstream>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <algorithm>

using namespace std;

int read_int(ifstream &ifs) {
    unsigned char bytes[4];
    ifs.read((char*)bytes, 4);
    if (!ifs) {
        cerr << "Loi doc file.\n";
        exit(1);
    }
    return (bytes[0] << 24) | (bytes[1] << 16) | (bytes[2] << 8) | bytes[3];
}

// Đọc ảnh MNIST
float** read_mnist_images(const char* filename, int &num_images) {
    ifstream ifs(filename, ios::binary);
    if (!ifs.is_open()) {
        cerr << "Khong mo duoc file anh: " << filename << endl;
        exit(1);
    }

    int magic = read_int(ifs);
    num_images = read_int(ifs);
    int rows = read_int(ifs);
    int cols = read_int(ifs);
    int size = rows * cols;

    float** images = new float*[num_images];
    for (int i = 0; i < num_images; ++i) {
        images[i] = new float[size];
        for (int j = 0; j < size; ++j) {
            unsigned char pixel;
            ifs.read((char*)&pixel, 1);
            images[i][j] = pixel / 255.0f;
        }
    }
    return images;
}

// Đọc nhãn MNIST
int* read_mnist_labels(const char* filename, int &num_labels) {
    ifstream ifs(filename, ios::binary);
    if (!ifs.is_open()) {
        cerr << "Khong mo duoc file nhan: " << filename << endl;
        exit(1);
    }

    int magic = read_int(ifs);
    num_labels = read_int(ifs);
    int* labels = new int[num_labels];
    for (int i = 0; i < num_labels; ++i) {
        unsigned char label;
        ifs.read((char*)&label, 1);
        labels[i] = (int)label;
    }
    return labels;
}

// Lớp Layer (1 tầng MLP)
struct Layer {
    float** weights;
    float* biases;
    float* outputs;
    float* inputs;
    float* deltas;
    int input_size, output_size;

    Layer(int in_size, int out_size) : input_size(in_size), output_size(out_size) {
        weights = new float*[out_size];
        srand(time(0));
        for (int i = 0; i < out_size; ++i) {
            weights[i] = new float[in_size];
            for (int j = 0; j < in_size; ++j) {
                // Khởi tạo Xavier
                weights[i][j] = ((rand() % 2000 - 1000) / 1000.0f) * sqrt(2.0f / in_size);
            }
        }
        biases = new float[out_size]();
        outputs = new float[out_size];
        deltas = new float[out_size];
        inputs = nullptr;
    }

    ~Layer() {
        for (int i = 0; i < output_size; ++i) delete[] weights[i];
        delete[] weights;
        delete[] biases;
        delete[] outputs;
        delete[] deltas;
    }

    // Lan truyền thuận
    float* forward(float* input) {
        inputs = input;
        for (int i = 0; i < output_size; ++i) {
            float z = biases[i];
            for (int j = 0; j < input_size; ++j)
                z += weights[i][j] * input[j];
            outputs[i] = max(0.0f, z); // ReLU
        }
        return outputs;
    }

    // Lan truyền ngược
    float* backward(float* grad_output, float lr) {
        float* grad_input = new float[input_size]();
        for (int i = 0; i < output_size; ++i) {
            float grad = grad_output[i] * (outputs[i] > 0 ? 1.0f : 0.0f);
            deltas[i] = grad;
            for (int j = 0; j < input_size; ++j) {
                grad_input[j] += grad * weights[i][j]; 
                weights[i][j] -= lr * grad * inputs[j];
            }
            biases[i] -= lr * grad;
        }
        return grad_input;
    }
};

// Softmax
void softmax(float* x, int size, float* probs) {
    float max_x = *max_element(x, x + size);
    float sum = 0;
    for (int i = 0; i < size; ++i) {
        probs[i] = exp(x[i] - max_x);
        sum += probs[i];
    }
    for (int i = 0; i < size; ++i) probs[i] /= sum;
}

// Cross entropy
float cross_entropy(float* probs, int label) {
    return -log(max(probs[label], 1e-9f));
}

int argmax(float* arr, int size) {
    return max_element(arr, arr + size) - arr;
}

int main() {
    const char* train_images_path = "C:/Users/thanh/OneDrive - Hanoi University of Science and Technology/Documents/mnist/train-images.idx3-ubyte";
    const char* train_labels_path = "C:/Users/thanh/OneDrive - Hanoi University of Science and Technology/Documents/mnist/train-labels.idx1-ubyte";

    int n_train, n_labels;
    float** train_images = read_mnist_images(train_images_path, n_train);
    int* train_labels = read_mnist_labels(train_labels_path, n_labels);

    Layer l1(784, 512);
    Layer l2(512, 128);
    Layer l3(128, 10);
    float lr = 0.05f; 
    int epochs = 5; 
    int batch_size = 128;

    ofstream csv_file("C:/Users/thanh/Downloads/training_results.csv");
    csv_file << "Epoch,Loss,Accuracy\n";

    for (int epoch = 0; epoch < epochs; ++epoch) {
        float loss = 0;
        int correct = 0;

        for (int i = 0; i < n_train; i += batch_size) {
            int current_batch_size = min(batch_size, n_train - i);

            for (int b = 0; b < current_batch_size; ++b) {
                float* out1 = l1.forward(train_images[i + b]);
                float* out2 = l2.forward(out1);
                float* out3 = l3.forward(out2);

                float probs[10];
                softmax(out3, 10, probs);

                loss += cross_entropy(probs, train_labels[i + b]);
                if (argmax(probs, 10) == train_labels[i + b]) correct++;

                float grad3[10];
                for (int j = 0; j < 10; ++j)
                    grad3[j] = probs[j] - (j == train_labels[i + b] ? 1.0f : 0.0f);

                float* grad2 = l3.backward(grad3, lr);
                float* grad1 = l2.backward(grad2, lr);
                float* grad0 = l1.backward(grad1, lr);

                delete[] grad2;
                delete[] grad1;
                delete[] grad0;
            }
        }

        float accuracy = 100.0f * correct / n_train;
        cout << "Epoch " << epoch + 1 << " | Loss: " << loss / n_train
             << " | Accuracy: " << accuracy << "%" << endl;
        csv_file << epoch + 1 << "," << loss / n_train << "," << accuracy << "\n";
    }

    csv_file.close();
    cout << "Da luu ket qua vao C:/Users/thanh/Downloads/training_results.csv\n";

    for (int i = 0; i < n_train; ++i) delete[] train_images[i];
    delete[] train_images;
    delete[] train_labels;

    return 0;
}
 
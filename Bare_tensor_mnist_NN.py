#Imports van libraries: torchvision voor de MNIST-dataset (een bibliotheek van handgeschreven cijfers voor machine learning herkenning) en numpy voor matrices
import torchvision
import os
import numpy as np


#Bestandlocatie van de dataset
script_dir = os.path.dirname(os.path.abspath(__file__))
save_dir = os.path.join(script_dir, "BARE_TENSOR_MNIST_NN")

os.makedirs(save_dir, exist_ok=True)

#Scheiden van de testvariant en de trainvariant
MNIST_train = torchvision.datasets.MNIST(root = save_dir, train = True,  download = True)
MNIST_test = torchvision.datasets.MNIST(root = save_dir, train = False,  download = True)

#Functie om van een PIL-bestand (een foto) een numpy-array van één dimensie te maken
def PIL_to_array(MNIST_iter,label_bool):
    image, label = MNIST_train[MNIST_iter]
    greyscale_map = list(image.getdata())
    PIL_as_numpy = np.array(greyscale_map)
    PIL_as_numpy_flattened = PIL_as_numpy
    PIL_as_numpy_flattened_normalized = PIL_as_numpy_flattened / 255.0
    if label_bool == True:
        return PIL_as_numpy_flattened_normalized, label
    elif label_bool == False or label_bool == None:
        return PIL_as_numpy_flattened_normalized

#Functie voor het maken van de weight-matrix
def weights_matrix(neurons_layer1,neurons_layer2):
    weights = np.random.uniform(-0.5, 0.5, (neurons_layer2, neurons_layer1))
    return weights

#Functie voor het maken van de bias-matrix
def biases_matrix(neurons_layer2):
    biases = np.random.uniform(-0.1, 0.1, (neurons_layer2,))
    return biases

#De softmax-functie, een non-lineaire functie voor de laatste laag. Alle outputs worden veranderd in een "percentage" (al loopt het tot 1.0, niet 100)
def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)

def one_hot(label, num_classes=10):
    oh = np.zeros(num_classes)
    oh[label] = 1.0
    return oh

#De klasse van het neurale netwerk. Het neurale netwerk is een klasse om maximale flexibiliteit te garanderen
class NeuralNetwork:
    #Initialisatie van het netwerk
    def __init__(self):
        self.hidden_layer = np.zeros(128)
        self.output_layer = np.zeros(10)
        self.weights_h = weights_matrix(784,len(self.hidden_layer))
        self.bias_h = biases_matrix(len(self.hidden_layer))
        self.weights_o = weights_matrix(len(self.hidden_layer),len(self.output_layer))
        self.bias_o = biases_matrix(len(self.output_layer))
    
    #Functie voor datakeuze: anders is de eerste laag, de afbeelding, hard-coded in het netwerk. Bij training moet dus steeds een nieuw netwerk worden aangemaakt, dat willen we niet
    def data_choice(self,  first_layer_iter_of_image):
        self.first_layer_iter_of_image = first_layer_iter_of_image
        self.first_layer = PIL_to_array(self.first_layer_iter_of_image, False)
        return self.first_layer

    #Het netwerk wordt hier gerund
    def run(self, data_choice):
        self.input = data_choice
        self.z_h = np.dot(self.weights_h, data_choice) + self.bias_h
        self.hidden_layer = np.maximum(0, self.z_h)
        self.z_o = np.dot(self.weights_o, self.hidden_layer) + self.bias_o
        self.output_layer = softmax(self.z_o)
        return self.output_layer

    # Backpropagation is het "leren" van het netwerk.
    def backprop(self, label, learning_rate=0.01):
        # --- Output laag ---
        delta_o = self.output_layer - one_hot(label)

        dW_o = np.outer(delta_o, self.hidden_layer)
        db_o = delta_o

        # --- Hidden laag ---
        delta_h = np.dot(self.weights_o.T, delta_o)
        delta_h *= (self.z_h > 0)

        dW_h = np.outer(delta_h, self.input)
        db_h = delta_h

        # --- Gewichten  updaten ---
        self.weights_o -= learning_rate * dW_o
        self.bias_o    -= learning_rate * db_o
        self.weights_h -= learning_rate * dW_h
        self.bias_h    -= learning_rate * db_h

    def loss(self, label):
        return -np.log(self.output_layer[label] + 1e-9)

#Hyperparameters
model = NeuralNetwork()
learning_rate = 0.01
epochs = 5

for epoch in range(epochs):
    total_loss = 0
    correct = 0

    for i in range(len(MNIST_train)):
        image, label = MNIST_train[i]
        data = np.array(list(image.getdata())) / 255.0

        model.input = data
        output = model.run(data)
        
        total_loss += model.loss(label)
        correct += int(np.argmax(output) == label)
        
        model.backprop(label, learning_rate)

    acc = correct / len(MNIST_train) * 100
    print(f"Epoch {epoch+1}: loss={total_loss/len(MNIST_train):.4f}, acc={acc:.1f}%")

correct = 0
total = len(MNIST_test)

for i in range(total):
    image, label = MNIST_test[i]
    data = np.array(list(image.getdata())) / 255.0

    output = model.run(data)
    prediction = np.argmax(output)

    if prediction == label:
        correct += 1

test_accuracy = correct / total * 100
print(f"Test accuracy: {test_accuracy:.2f}%")

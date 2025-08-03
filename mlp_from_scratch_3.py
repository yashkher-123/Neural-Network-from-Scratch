# started 7-30-2025

class Network:

    def __init__(self,layers,inputs,outputs):
        # expected input for init: [(nodes,activation), (nodes,activation)...]

        # layer_list is a list with all of the Layer objects in the network 
        #   each layer has parameters (number of nodes, activation function)
        # input data format [[example 1 vector], [example 2 vector]...] assumes all vectors have same dimensions
        #   to find first iteration of prev_outout_size, need to find len(input data[0])

        self.layers = layers
        self.layer_list = [] # list of every single layer in the network
        self.inputs = inputs # the input layer is not going to be considered a layer in the network
        self.outputs = outputs


        prev_output_size = len(self.inputs[0]) # first iteration of loop needs len of input to setup first hidden layer's weights
        for layer in self.layers: # go through init layers input to create layers
            num_nodes = layer[0] # get the number of nodes in that layer
            activation = layer[1] # get activation function for that layer
            self.layer_list.append(Layer(num_nodes, activation, prev_output_size)) # add new layer with those attributes
            prev_output_size = num_nodes # for next layer, save this layer's size

        # the output layer is also one of the layers in the net, and its shape must be defined by the user



    def forward(self):

        net_output = []
        # go through every example in input data, make prediction, store in arr
        for example in self.inputs:
            input_arr = example # input_arr will first be the example data, then the 1st layer node vals, then the 2nd layer node vals, etc
            # feed input arr through network to find predicted output
            for current_layer in self.layer_list:
                output_arr = [] # reset output layer to blank list
                output_arr = current_layer.get_output(input_arr) # get node values from that layer

                input_arr = output_arr  # reset input arr

            net_output.append(input_arr) # one model gets prediction for an example, add it to model output

        return net_output
    
    def eval(self,metric):

        predictions = np.array(self.forward())  # shape (2, 1)
        actual = np.array(self.outputs)         # shape (2,) or (2,1)

        # reshape predictions to actual's shape before subtraction
        predictions = predictions.reshape(actual.shape)

        diff = actual - predictions # takes difference of all corresponding elements
        
        if metric.lower() == "mse":
            mse = diff**2 # squared difference
            mse = np.mean(mse)
            return mse
        if metric.lower() == "mae":
            mae = np.mean(diff) # get average of all difference
            return abs(mae)
        if metric.lower() == "difference":
            return diff # return array of all differences, for debugging
        


    def backward(self, increment, learning_rate, metric):

        # go through every layer, every node, every parameter to apply gradient descent (non-calc)
        for layer in self.layer_list:
            for node in layer.nodes_list:
                for x in range(len(node.weights)):

                    original_loss = self.eval(metric)
                    node.weights[x] += increment
                    new_loss = self.eval(metric)
                    gradient = (new_loss-original_loss)/increment
                    # if gradient is positive, that means increasing the weight increases the loss
                    #   this means that weight has to decrease (move in opposite direction as gradient)
                    # if gradient is negative, that means increasing the weight decreases th loss
                    #   this means that weight has to increase (move in opposite direction as gradient)
                    node.weights[x] -= increment # reset that change in weight that was used to find gradient

                    node.weights[x] -= gradient * learning_rate


                # same process for the node's bias
                original_loss = self.eval(metric)
                node.bias += increment
                new_loss = self.eval(metric)
                gradient = (new_loss-original_loss)/increment
                node.bias -= increment
                node.bias -= gradient * learning_rate



    def fit(self, epochs, learning_rate, metric):
        for x in range(epochs):
            self.backward(0.0001,learning_rate,metric)
            print(self.eval("mae"))




class Layer:
    # nodes_list is a list with all the Neuron objects in that layer


    def __init__(self,num_nodes,activation,prev_num_nodes):
        self.num_nodes = num_nodes
        self.activation = activation # activation function for all neurons in layer
        self.nodes_list = [] # list of all neurons in layer
        self.prev_num_nodes = prev_num_nodes
        for x in range(self.num_nodes): # add nodes to the layer
            self.nodes_list.append(Neuron(self.activation,prev_num_nodes))

    def get_output(self,input_nodes):

        # using list of outputs from prev layer, get outputs for current layer
        output_list = []
        for node in self.nodes_list: # give each neuron in the layer the node values from prev layer to compute its own node value, put it all in list
            output_list.append(node.weighted_sum(input_nodes))
        return output_list



class Neuron:
    # final_sum is the weighted sum + bias with the activation function applied to it for that neuron

    def __init__(self,activation,prev_input_size):

        # the weights is the list of weights for that node's connection to every node in prev layer
        self.activation = activation
        self.bias = np.random.default_rng().random()
        self.weights = []
        for x in range(prev_input_size): # must be prev input size because the node has to connect to every weight in the prev layer
            self.weights.append(np.random.default_rng().random())

    # different activation functions
    def no_act(self,value):
        return value
    def relu_act(self,value):
        return max(0,value)
    def sig_act(self,value):
        return 1 / (1 + math.exp(-value))
    def tanh_act(self,value):
        return (math.exp(value) - math.exp(-value)) / (math.exp(value) + math.exp(-value))
    def leaky_relu_act(self,value,slope):
        if value >= 0:
            return value
        else:
            return value*slope
    

    def weighted_sum(self,input_arr): # sum of all prev neurons * weight and the bias, then activation
        # input arr is the node values from the previous layer
        final_sum = np.dot(input_arr,self.weights).item() + self.bias # take dot product and add bias
        # .item() works instead of wrapping an int() around it and is safer

        # activation functions applied to final value before returning
        if self.activation.lower() == "relu":
            return self.relu_act(final_sum)
        if self.activation.lower() == "none":
            return self.no_act(final_sum)
        if self.activation.lower() == "sigmoid":
            return self.sig_act(final_sum)
        if self.activation.lower() == "tanh":
            return self.tanh_act(final_sum)
        if self.activation.lower() == "leaky relu":
            return self.leaky_relu_act(final_sum,0.1)












import math
import numpy as np



net_layers = [
    (4,"leaky relu"),
    (6,"leaky relu"),
    (3,"leaky relu"),
    (1,"none")
]
# input_data = [[1,2,3],[4,5,6]]
# output_data = [50,100]

input_data = [
    [1, 0.5, 1],
    [2, 1.5, 2],
    [3, 0.1, 3],
    [4, 3.0, 4],
    [5, 2.5, 5],
    [6, 4.0, 6],
    [7, 3.5, 7],
    [8, 2.0, 8],
    [9, 5.0, 9],
    [10, 4.5, 10],
    [11, 6.0, 11],
    [12, 5.5, 12],
    [13, 7.0, 13],
    [14, 6.5, 14],
    [15, 7.5, 15],
    [16, 8.0, 16],
    [17, 8.5, 17],
    [18, 9.0, 18],
    [19, 9.5, 19],
    [20, 10.0, 20],
    [21, 10.5, 21],
    [22, 11.0, 22],
    [23, 11.5, 23],
    [24, 12.0, 24],
    [25, 12.5, 25]
]

output_data = [
    910.03,
    1327.84,
    1863.00,
    2509.77,
    3266.45,
    2629.04,
    3481.57,
    4187.96,
    4994.62,
    5915.42,
    6761.59,
    7696.46,
    8687.24,
    9741.92,
    10780.02,
    11901.53,
    13006.45,
    14194.79,
    15366.54,
    16521.70,
    17660.27,
    18782.26,
    19887.65,
    20976.46,
    22048.68
]




net = Network(net_layers, input_data,output_data)

# epochs, learning rate, metric
net.fit(150,0.00005,"mae")



# CHANGES:
# initialized all weights and biases to random number between 0 and 1
# added Network.backward() that goes through every node in the network and updates the weights using gradient descent
# added Network.fit() to train the model, where you can specify the epochs, learning rate, and loss metric
# used chatgpt to generate some training data (asked it to make some complex math equation and make sample data to model it)

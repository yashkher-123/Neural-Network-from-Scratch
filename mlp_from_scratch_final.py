# started 7-31-2025

import math
import numpy as np

rng_value = np.random.default_rng(5) # object contains a reproducible sequence of random #s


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



    def forward(self,input):

        net_output = []
        # go through every example in input data, make prediction, store in arr
        for example in input:
            input_arr = example # input_arr will first be the example data, then the 1st layer node vals, then the 2nd layer node vals, etc
            # feed input arr through network to find predicted output
            for current_layer in self.layer_list:
                output_arr = [] # reset output layer to blank list
                output_arr = current_layer.get_output(input_arr) # get node values from that layer

                input_arr = output_arr  # reset input arr

            net_output.append(input_arr) # one model gets prediction for an example, add it to model output

        return net_output
    
    def eval(self,input,output,metric):

        predictions = np.array(self.forward(input))
        actual = np.array(output)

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

                    original_loss = self.eval(self.inputs,self.outputs,metric)
                    node.weights[x] += increment
                    new_loss = self.eval(self.inputs,self.outputs,metric)
                    gradient = (new_loss-original_loss)/increment
                    # if gradient is positive, that means increasing the weight increases the loss
                    #   this means that weight has to decrease (move in opposite direction as gradient)
                    # if gradient is negative, that means increasing the weight decreases th loss
                    #   this means that weight has to increase (move in opposite direction as gradient)
                    node.weights[x] -= increment # reset that change in weight that was used to find gradient

                    node.weights[x] -= gradient * learning_rate


                # same process for the node's bias
                original_loss = self.eval(self.inputs,self.outputs,metric)
                node.bias += increment
                new_loss = self.eval(self.inputs,self.outputs,metric)
                gradient = (new_loss-original_loss)/increment
                node.bias -= increment
                node.bias -= gradient * learning_rate



    def fit(self, epochs, learning_rate, metric,history):
        for x in range(epochs):
            self.backward(0.00001,learning_rate,metric)
            if history: # allow user to see model loss history
                print(self.eval(self.inputs,self.outputs,metric))


    def test(self,X_test,y_test,metric):
        return self.eval(X_test,y_test,metric)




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
        self.bias = rng_value.random()
        self.weights = []
        for x in range(prev_input_size): # must be prev input size because the node has to connect to every weight in the prev layer
            self.weights.append(rng_value.random())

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







net_layers = [
    (4,"leaky relu"),
    (6,"leaky relu"),
    (3,"leaky relu"),
    (2,"leaky relu"),
    (1,"none")
]
# input_data = [[1,2,3],[4,5,6]]
# output_data = [50,100]

input_train = [
    [10, 12.0, 11, 100],
    [12, 10.5, 13, 90],
    [14, 9.0, 15, 80],
    [16, 11.5, 12, 85],
    [18, 10.0, 14, 95],
    [20, 8.5, 13, 75],
    [22, 13.0, 15, 70],
    [24, 12.5, 14, 60],
    [26, 11.0, 13, 65],
    [28, 9.5, 12, 55],
    [30, 14.0, 15, 50],
    [32, 13.5, 14, 45],
    [34, 12.0, 13, 40],
    [36, 11.5, 12, 35],
    [38, 10.0, 11, 30],
    [40, 9.5, 10, 25],
    [42, 8.0, 9, 20],
    [44, 7.5, 8, 15]
]

output_train = [
    11.60,
    13.72,
    17.36,
    21.13,
    24.50,
    27.99,
    37.03,
    41.82,
    45.96,
    51.79,
    62.53,
    68.92,
    75.94,
    83.68,
    91.50,
    99.57,
    108.90,
    118.13
]



input_test = [
    [11, 13.0, 12, 88],
    [15, 10.0, 14, 77],
    [17, 12.0, 13, 66],
    [19, 11.0, 12, 55],
    [21, 9.5, 11, 44],
    [23, 8.5, 10, 33],
    [25, 7.5, 9, 22],
    [27, 6.5, 8, 18],
    [29, 10.0, 10, 25],
    [31, 11.5, 12, 36]
]


output_test = [
    13.8442,
    19.241,
    23.2094,
    27.3866,
    30.4778,
    35.4428,
    39.8974,
    45.2886,
    54.047,
    63.4592
]

net = Network(net_layers, input_train,output_train)

# epochs, learning rate, metric, history
net.fit(100,0.00008,"mse",False)
print()
print(net.test(input_test,output_test,"mse"))



# CHANGES:
# took out some of the data from the input and output arrays to be used for testing
#   created input_train, output_train, input_test, output_test
# created Network.test() to see how model does with unseen data
#   needed to update parameters for Network.forward() and Network.eval() so that inputs/outputs can be specified
# had chatgpt generate fake data, but with one more feature than in previous version and with some random noise added
# setup a random seed at the top of program and used that to initialize model parameters so that model results are the same after each run
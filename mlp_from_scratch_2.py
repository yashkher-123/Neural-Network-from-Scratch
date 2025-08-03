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
        self.bias = 0
        self.weights = []
        for x in range(prev_input_size): # must be prev input size because the node has to connect to every weight in the prev layer
            self.weights.append(1)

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
    (3,"relu"),
    (4,"relu"),
    (1,"none")
]
input_data = [[1,2,3],[4,5,6]]
output_data = [50,100]

net = Network(net_layers, input_data,output_data)
print(net.forward())

print(net.eval("mae"))


# CHANGES:
# in Neuron.weighted_sum() i changed the for loop to a np dot product
# changed format of network input data to be 2d array, and the network adapts the connections from input -> 1st layer to fit dimensions (see Network.init)
#   network outputs a 2d arr where every output represents the network's predictions form the corresponding input vector
#   had to change Network.forward() method to allow it to iterate through every example in input data
# created Network.eval() method to compare actual vs predicted with different metrics

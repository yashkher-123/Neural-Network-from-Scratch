# started 7-28-2025

class Network:

    def __init__(self,layers,inputs):
        # expected input for init: [(nodes,activation), (nodes,activation)...]

        # layer_list is a list with all of the Layer objects in the network 
        #   each layer has parameters (number of nodes, activation function)
        self.layers = layers
        self.layer_list = [] # list of every single layer in the network
        self.inputs = inputs # the input layer is not going to be considered a layer in the network


        prev_output_size = len(self.inputs) # first iteration of loop needs len of input to setup first hidden layer's weights
        for layer in self.layers: # go through init layers input to create layers
            num_nodes = layer[0] # get the number of nodes in that layer
            activation = layer[1] # get activation function for that layer
            self.layer_list.append(Layer(num_nodes, activation, prev_output_size)) # add new layer with those attributes
            prev_output_size = num_nodes # for next layer, save this layer's size



    def forward(self):
        input_nodes = self.inputs

        for current_layer in self.layer_list:
            output_arr = [] # reset output layer to blank list
            output_arr = current_layer.get_output(input_nodes) # get node values from that layer

            #for neuron in current_layer.nodes_list: # iterate through every node value in that layer
            #    output_arr.append(neuron.weighted_sum(input_nodes)) # input layer isnt a layer, instead used as inputs for first hidden layer
            input_nodes = output_arr  # reset input_nodes

        return input_nodes


    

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
        for node in self.nodes_list:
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
        final_sum = self.bias
        for x in range(len(input_arr)):
            final_sum += input_arr[x] * self.weights[x] # get a node value from prev layer and multiply by corresponding weight, get sum
        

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
            return self.leaky_relu_act(final_sum)









import math





net_layers = [
    (3,"relu"),
    (4,"relu"),
    (1,"none")
]
input_data = [1,2,3]

net = Network(net_layers, input_data)
print(net.forward())



# create network
# add specified layers
# add specified nodes to each layer
#   each node should have its own bias and a list of weights for each of its connections to nodes in the last layer
# in forward pass, input list should be passed on to first hidden layer
# each hidden layer takes in the previous layer's inputs, applies it own weights, biases, activation, and uses that for the next input

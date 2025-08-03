Creating and training a fully connected neural network from scratch
Project made between 7-28-2025 to 7-31-2025
(to see final product - open mlp_from_scratch_final.py)

My goal in this project was to deepen my understanding of the structure of a neual network and how backpropagation works. This project gave me insight as to how neural networks work under the hood. I made and trained this network completely from scratch, without any deep learning or machine learning libraries.

Libraries used:
numpy (for optimized array operations) and math (for activation functions)

This project is split into 3 main parts, with one final part with the final touches.


PART 1 - network architecture and forward pass:

I started by creating 3 classes - the Network class, the Layer, and the Neuron class. The Network class contained a list of all the Layer objects, each Layer object had a list of its Neuron objects, and each Neuron object stored its parameters and activation function.
Upon initializing the network. All of these lists would be created by their respective classes.
By using Network.forward(), the network would iterate through every layer by feeding it the outputs of the previous layer (or just the input data if it was the first hidden layer) and then getting the output of that layer so that it could pass on to the next layer.


PART 2 - output evaluation:

The main addition to the program in this part was the Network.eval() function, where it would check the network's predictions against the actual expected outputs. The metric to define the loss could be chosen as a parameter to the eval() method.


PART 3 - backprop/gradient descent:

After completing the forward pass and finding the loss, I needed a way for the model to change its parameters to decrease the loss.
As of making this project, I do know have the calculus knowledge required to implement true backprop, so I used a less efficient way of calcuating the slope of the loss curve. For each parameter in the loss function, I would increment it by a small amount to see how it would affect the loss. By using that slope/gradient paired with the learning rate, the network would change that parameter to decrease the loss. All of this was put in the Network.backward() method.
In the Network.fit() method, the learning rate, epochs, and loss metric could be given as parameters to the method when training the model.




USAGE INSTRUCTIONS:

Syntax for creating network: Network(network_layers, input_train, output_train)
network_layers must be formatted like this:
net_layers = [
    (num_nodes,"activation_func"),
    (num_nodes,"activation_func"),
    (num_nodes,"activation_func"),
]
Activation functions: "relu", "sigmoid", "tanh", "leakyrelu" (negative slope set to 0.1), "none".
The last layer of network_layers is considered the output layer, so it needs to have the appropriate activation.


Syntax for training network: Network.fit(epochs,learning_rate,loss_metric,history)
Model does not use mini-batches, instead it updates parameters after every epoch.
Loss_metric can either be "mse" or "mae". "mse" loss sometimes does not work because the loss amount can get out of range.
history means that after every epoch, the program will print out the current loss using the given loss_metric.


Syntax for testing network: Network.test(input_test,output_test,loss_metric)
loss_metric can either be "mse" or "mae"
This method only retuns the test loss, it does not print it.



The following I used chatgpt to do:
Creation of fake data to feed the network for training and testing.
Syntax for predictions.reshape(actual.shape) in Network.eval() method. The "predictions" array and "actual" array had different shapes, and I didn't know how to reshape them.
Equations for the sigmoid and tanh activation functions.

Everything else was written by me.
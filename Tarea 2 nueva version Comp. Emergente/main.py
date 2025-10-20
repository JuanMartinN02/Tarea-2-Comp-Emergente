import numpy as np
import matplotlib.pyplot as plt
import pickle
import os

# Utilidades de datos

def load_dataset(path):
    import pandas as pd
    df = pd.read_csv(path)
    data = df.values
    X = data[:, :-1].astype(float)
    y_raw = data[:, -1]
    # map classes to 0..C-1
    classes, y_mapped = np.unique(y_raw, return_inverse=True)
    y = y_mapped.astype(int)
    return X, y, classes

def one_hot(y, C):
    Y = np.zeros((y.size, C))
    Y[np.arange(y.size), y] = 1
    return Y

# Funciones de activación

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def sigmoid_deriv(a):
    return a * (1 - a)

def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    expz = np.exp(z)
    return expz / np.sum(expz, axis=1, keepdims=True)

def relu(z):
    return np.maximum(0, z)

def relu_deriv(a):
    return (a > 0).astype(float)

# Clase MLP

class MLP:
    def __init__(self, n_in, n_out, hidden_layers):
        self.n_in = n_in
        self.n_out = n_out
        self.hidden_layers = list(hidden_layers)
        # pesos y biases: lista de arrays
        layer_sizes = [n_in] + self.hidden_layers + [n_out]
        self.weights = []
        self.biases = []
        for i in range(len(layer_sizes)-1):
            # inicialización He (para ReLU)
            W = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * np.sqrt(2.0 / max(1, layer_sizes[i]))
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(W)
            self.biases.append(b)

    def forward(self, X):
        a = X.copy()
        activations = [a]
        zs = []
   
        for W, b in zip(self.weights[:-1], self.biases[:-1]):
            z = a.dot(W) + b
            a = relu(z)
            zs.append(z)
            activations.append(a)
        # capa de salida: softmax
        W, b = self.weights[-1], self.biases[-1]
        z = a.dot(W) + b
        a = softmax(z)
        zs.append(z)
        activations.append(a)
        return activations, zs

    def predict_proba(self, X):
    
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)
        activations, _ = self.forward(X)
        return activations[-1]

    def predict(self, X):
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def compute_loss(self, X, Y_onehot):
        probs = self.predict_proba(X)
        # cross-entropy
        eps = 1e-12
        loss = -np.mean(np.sum(Y_onehot * np.log(probs + eps), axis=1))
        return loss

    def train(self, X, y, epochs=100, lr=0.01, verbose=True):

        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

        n_samples = X.shape[0]
        C = self.n_out
        Y = one_hot(y, C)
        losses = []
        for ep in range(1, epochs+1):
            # forward
            activations, zs = self.forward(X)
            probs = activations[-1]
            loss = -np.mean(np.sum(Y * np.log(probs + 1e-12), axis=1))
            losses.append(loss)

            # backward (full-batch)
            grads_W = [np.zeros_like(W) for W in self.weights]
            grads_b = [np.zeros_like(b) for b in self.biases]

            # output layer gradient
            delta = (probs - Y) / n_samples  # shape (N, C)
            a_prev = activations[-2]
            grads_W[-1] = a_prev.T.dot(delta)
            grads_b[-1] = np.sum(delta, axis=0, keepdims=True)

            # propagate backwards through hidden layers
            delta_prev = delta
            for l in range(len(self.hidden_layers)-1, -1, -1):
                W_next = self.weights[l+1]
                z = zs[l]
                a = activations[l+1]
                delta = delta_prev.dot(W_next.T) * relu_deriv(a)
                a_prev = activations[l]
                grads_W[l] = a_prev.T.dot(delta)
                grads_b[l] = np.sum(delta, axis=0, keepdims=True)
                delta_prev = delta

            # Gradient descent update
            for i in range(len(self.weights)):
                self.weights[i] -= lr * grads_W[i]
                self.biases[i]  -= lr * grads_b[i]

            if verbose and (ep % max(1, epochs//10) == 0 or ep == 1 or ep == epochs):
                print(f"Época {ep}/{epochs} - Loss: {loss:.6f}")
        return losses

    def save(self, path):
        payload = {
            'n_in': self.n_in,
            'n_out': self.n_out,
            'hidden_layers': self.hidden_layers,
            'weights': self.weights,
            'biases': self.biases
        }
        with open(path, 'wb') as f:
            pickle.dump(payload, f)
        print(f"Red guardada en: {path}")

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            payload = pickle.load(f)
        mlp = MLP(payload['n_in'], payload['n_out'], payload['hidden_layers'])
        mlp.weights = payload['weights']
        mlp.biases = payload['biases']
        print(f"Red cargada desde: {path}")
        return mlp

# Graficos

def plot_data_scatter(X, y, classes, title="Datos"): 
    fig = plt.figure()
    if X.shape[1] >= 3:
        from mpl_toolkits.mplot3d import Axes3D
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(X[:,0], X[:,1], X[:,2], c=y, marker='o')
        ax.set_xlabel('x1'); ax.set_ylabel('x2'); ax.set_zlabel('x3')
    else:
        ax = fig.add_subplot(111)
        ax.scatter(X[:,0], X[:,1], c=y, marker='o')
        ax.set_xlabel('x1'); ax.set_ylabel('x2')
    ax.set_title(title)
    plt.tight_layout()
    return fig


def plot_pred_correctness(X, y_true, y_pred, title="Predicciones (correcto/incorrecto)"):
    fig = plt.figure()
    if X.shape[1] >= 3:
        from mpl_toolkits.mplot3d import Axes3D
        ax = fig.add_subplot(111, projection='3d')
        correct = (y_true == y_pred)
        ax.scatter(X[correct,0], X[correct,1], X[correct,2], marker='o', label='correcto')
        ax.scatter(X[~correct,0], X[~correct,1], X[~correct,2], marker='x', label='incorrecto')
        ax.set_xlabel('x1'); ax.set_ylabel('x2'); ax.set_zlabel('x3')
    else:
        ax = fig.add_subplot(111)
        correct = (y_true == y_pred)
        ax.scatter(X[correct,0], X[correct,1], marker='o', label='correcto')
        ax.scatter(X[~correct,0], X[~correct,1], marker='x', label='incorrecto')
        ax.set_xlabel('x1'); ax.set_ylabel('x2')
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    return fig


def plot_loss_curve(losses, title='Error por época'):
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.plot(range(1, len(losses)+1), losses)
    ax.set_xlabel('Época')
    ax.set_ylabel('Loss (cross-entropy)')
    ax.set_title(title)
    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, classes, title='Matriz de confusión'):
    C = len(classes)
    cm = np.zeros((C, C), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    fig = plt.figure()
    ax = fig.add_subplot(111)
    cax = ax.matshow(cm)
    fig.colorbar(cax)
    ax.set_xlabel('Predicción')
    ax.set_ylabel('Verdadero')
    ax.set_title(title)
    ax.set_xticks(range(C))
    ax.set_yticks(range(C))
    plt.tight_layout()
    return fig

# Menu

def prompt_int(prompt, default=None):
    s = input(f"{prompt}" + (f" [{default}]" if default is not None else "") + ": ")
    if s.strip() == "" and default is not None:
        return default
    return int(s)


def main_menu():
    mlp = None
    classes = None
    while True:
        print('\nMenú principal')
        print('1) Crear nuevo perceptrón multicapa')
        print('2) Cargar perceptrón desde archivo')
        print('3) Salir')
        choice = input('Elija opción: ').strip()
        if choice == '1':
            n_in = prompt_int('Número de neuronas de entrada')
            n_out = prompt_int('Número de neuronas de salida')
            n_hidden = prompt_int('Número de capas ocultas (0 = ninguna)', default=1)
            hidden_sizes = []
            for i in range(n_hidden):
                h = prompt_int(f'Número de neuronas en la capa oculta {i+1}')
                hidden_sizes.append(h)
            mlp = MLP(n_in, n_out, hidden_sizes)
            print('Perceptrón creado.')
            sub_menu(mlp)
        elif choice == '2':
            path = input('Ruta del archivo (.pkl): ').strip()
            if not os.path.exists(path):
                print('Archivo no existe.')
                continue
            try:
                mlp = MLP.load(path)
                sub_menu(mlp)
            except Exception as e:
                print('Error al cargar:', e)
        elif choice == '3':
            print('Saliendo...')
            break
        else:
            print('Opción inválida.')


def sub_menu(mlp):
    classes = None
    while True:
        print('\nMenú red')
        print('1) Entrenar con archivo')
        print('2) Probar con archivo (forward)')
        print('3) Guardar red')
        print('4) Volver al menú principal')
        choice = input('Elija opción: ').strip()
        if choice == '1':
            path = input('Archivo de entrenamiento (CSV): ').strip()
            if not os.path.exists(path):
                print('Archivo no existe.')
                continue
            X, y, classes = load_dataset(path)
            # verificar tamaños
            if X.shape[1] != mlp.n_in:
                print(f"Error: número de entradas del archivo ({X.shape[1]}) != neuronas de entrada de la red ({mlp.n_in}).")
                continue
            # si salida no coincide: revisar n_out
            C = len(classes)
            if C != mlp.n_out:
                print(f"Error: número de clases en archivo ({C}) != neuronas de salida ({mlp.n_out}).")
                continue
            epochs = prompt_int('Número de épocas', default=100)
            lr = float(input('Tasa de aprendizaje (ej. 0.001) [0.001]: ') or 0.001)
            losses = mlp.train(X, y, epochs=epochs, lr=lr)
            # plotting
            fig1 = plot_data_scatter(X, y, classes, title='Datos de entrenamiento')
            y_pred = mlp.predict(X)
            fig2 = plot_pred_correctness(X, y, y_pred)
            fig3 = plot_loss_curve(losses)
            plt.show()
        elif choice == '2':
            path = input('Archivo de prueba (CSV): ').strip()
            if not os.path.exists(path):
                print('Archivo no existe.')
                continue
            X, y, classes = load_dataset(path)
            if X.shape[1] != mlp.n_in:
                print(f"Error: número de entradas del archivo ({X.shape[1]}) != neuronas de entrada de la red ({mlp.n_in}).")
                continue
            C = len(classes)
            if C != mlp.n_out:
                print(f"Error: número de clases en archivo ({C}) != neuronas de salida ({mlp.n_out}).")
                continue
            # forward
            y_pred = mlp.predict(X)
            # plots
            fig1 = plot_data_scatter(X, y, classes, title='Datos de prueba')
            fig2 = plot_pred_correctness(X, y, y_pred)
            fig3 = plot_confusion_matrix(y, y_pred, classes)
            plt.show()
        elif choice == '3':
            path = input('Guardar en (ruta .pkl): ').strip()
            try:
                mlp.save(path)
            except Exception as e:
                print('Error al guardar:', e)
        elif choice == '4':
            break
        else:
            print('Opción inválida.')

main_menu()

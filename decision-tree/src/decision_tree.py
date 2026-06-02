import numpy as np
from src.numpy_practice import find_mode, is_binary


class Node():
    def __init__(self, return_value=None, split_value=None,
                 attribute_name=None, attribute_index=None, branches=None):
        """
        This class implements a tree structure with multiple branches at each node.

        If this is a leaf node, return_value must hold the predicted class.
            In a leaf node, branches is an empty list, and all of
            attribute_name, attribute_index, and split_value should be None.

        If this is not a leaf node, return_value should be None.
            In non-leaf node, branches should be a list of Node objects,
            and all of attribute_name, attribute_index, and split_value
            should have non-None values.

        Arguments:
            branches (list): List of Node classes. Used to traverse the tree. In a
                binary decision tree, the length of this list is either 2 (for
                non-leaf nodes) or 0 (at a leaf node).
            attribute_name (str): If not a leaf, contains name of attribute
                that the tree splits the data on. Used for visualization (see
                `DecisionTree.visualize`).
            attribute_index (float): If not a leaf, contains the index of the
                feature vector for the given attribute. Should correspond to
                self.attribute_name.
            split_value (int or float): If not a leaf, contains the value that
                data should be compared to along the given attribute.
            return_value (int): If this is a leaf, the value that this node
                should return.
        """

        if branches is None:
            branches = []
        self.branches = branches
        self.attribute_name = attribute_name
        self.attribute_index = attribute_index
        self.split_value = split_value
        self.return_value = return_value

        msg = "A Node should have either a split_value or a return_value, not both"
        assert split_value is None or return_value is None, msg
        return_types = (type(None), float, int, np.number)
        msg = f"A return value should be a float, int, or None, not a {type(return_value)}."
        assert isinstance(return_value, return_types), msg


class DecisionTree():
    def __init__(self, attribute_names):
        """
        This class implements a binary decision tree learner for examples with
        categorical attributes. Use the ID3 algorithm for implementing the Decision
        Tree: https://en.wikipedia.org/wiki/ID3_algorithm

        A decision tree is a machine learning model that fits data with a tree
        structure. Each branching point along the tree marks a decision (e.g.
        today is sunny or today is not sunny). Data is filtered by the value of
        each attribute to the next level of the tree. At the next level, the process
        starts again with the remaining attributes, recursing on the filtered data.

        Which attributes to split on at each point in the tree are decided by the
        information gain of a specific attribute.

        Here, you will implement a binary decision tree that uses the ID3 algorithm.
        Your decision tree will be contained in `self.tree`, which consists of
        nested Node classes (see above).

        Args:
            attribute_names (list): list of strings containing the attribute names for
                each feature (e.g. chocolatey, good_grades, etc.)

        """
        self.attribute_names = attribute_names
        self.tree = None

    def _check_input(self, features):
        if features.shape[1] != len(self.attribute_names):
            raise ValueError(
                "Number of features and number of attribute names must match!"
            )

    def visualize(self, branch=None, level=0):
        """
        Visualization of a decision tree. Implemented for you to check your work and to
        use as an example of how to use the given classes to implement your decision
        tree.
        """
        if branch is None:
            branch = self.tree
        self._visualize_helper(branch, level)

        if len(branch.branches) > 0:
            left, right = branch.branches
            if left is not None:
                self.visualize(left, level + 1)

            if left is not None and right is not None:
                tab_level = "  " * level
                print(f"{level}: {tab_level} else:")

            if right is not None:
                self.visualize(right, level + 1)

    def _visualize_helper(self, tree, level):
        """
        Helper function for visualize a decision tree at a given level of recursion.
        """
        tab_level = "  " * level
        if len(tree.branches) == 0:
            print(f"{level}: {tab_level} Predict {tree.return_value}")
        elif len(tree.branches) == 2:
            print(f"{level}: {tab_level} if {tree.attribute_name} <= {tree.split_value:.1f}:")

    def fit(self, features, labels, default=0):
        """
        Takes in the features as a numpy array and fits a decision tree to the labels.
        You shouldn't need to edit this function, but you need to implement the
        self._create_tree function that is called.

        Args:
            features (np.array): numpy array of size (N, K) containing
                examples, where N is number of examples and K is number of
                features (attributes).
            labels (np.array): numpy array of size (N, 1) containing class
                labels (targets) for each of the N examples.
        Returns:
            None: It should update self.tree with a built decision tree.
        """
        self._check_input(features)

        self.tree = self._create_tree(
            features=features,
            labels=labels,
            used_attributes=[],
            default=default,
        )

    def _create_tree(self, features, labels, used_attributes, default):
        '''
        Create a decision tree, recursively.

        1. If no data remains, return a leaf node with return_value `default`
            (e.g., if labels and features are both empty).

        2. If all labels are the same, return a leaf node with
            that label as the return_value.

        3. For each attribute, compute the information gain from splitting on it

        3.1. If that attribute is in `used_attributes`, instead set information
            gain to -1 to prevent us from reusing it.
        3.2. If all attributes are used, return a leaf node with the mode class.

        3.3.1 If at least one attribute, has a non-negative information gain,
            select `best_attribute` with the largest information gain.
        3.3.2 Split data (feature & label) according to attribute values,
            where: `attribute_values = features[:, best_attribute]`.
        3.3.3 If that attribute's values are binary, split on 0.5;
            Otherwise, split on the median of the attribute values.

        3.4 Create a non-leaf node with the specified attribute_name,
              attribute_index, and split_value, and then *recursively*
              set build its branches using self._create_tree.
              After recursing, return the node.
        '''

        if len(labels) == 0:
            return Node(return_value=default)
        
        if len(np.unique(labels)) == 1:
            return Node(return_value=labels[0, 0])
        
        num = features.shape[1]
        gains = []

        for i in range(num):
            if i in used_attributes:
                gains.append(-1)
            else:
                gain = information_gain(features, i, labels)
                gains.append(gain)

        if all(j < 0 for j in gains):
            mode = find_mode(labels)
            return Node(return_value=mode)
        
        best = np.argmax(gains)
        attribute_values = features[:, best]
        
        if is_binary(attribute_values):
            split_value = 0.5
        else:
            split_value = np.median(attribute_values)
            
        left = attribute_values <= split_value
        right = attribute_values > split_value
        left_features = features[left]
        left_labels = labels[left]
        right_features = features[right]
        right_labels = labels[right]
        
        curr_default = find_mode(labels)
        curr_attributes = used_attributes + [best]

        left_branch = self._create_tree(left_features, left_labels, curr_attributes, curr_default)
        right_branch = self._create_tree(right_features, right_labels, curr_attributes, curr_default)

        node = Node(
            attribute_name=self.attribute_names[best],
            attribute_index=best,
            split_value=split_value,
            branches=[left_branch, right_branch]
        )
        
        return node
    
    
    def predict_helper(self, features, node):
     
     if len(node.branches) == 0:
        return node.return_value
     
     attribute_value = features[node.attribute_index]
     
     if attribute_value <= node.split_value:
        return self.predict_helper(features, node.branches[0])
     else:
        return self.predict_helper(features, node.branches[1])  


    def predict(self, features):
        """
        Predicts label for each example in features using the trained model.

        For example, if you have a decision tree that's visualized as:
            0:  if Outlook <= 0.5:
            1:    if Temp <= 0.5:
            2:      Predict 1
            1:    else:
            2:      Predict 0
            0:  else:
            1:    Predict 1

        then if `tree.attributes = ["Outlook", "Temp"]` and
            `features = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])`,
            then `tree.predict(features)` should return:
            `array([1, 0, 1, 1])`

        Args:
            features (np.array): numpy array of shape (N, K) where N is number
                of examples and K is number of features (attributes).
        Returns:
            predictions (np.array): numpy array of size (N, 1) containing
                our model's guess for the labels corresponding to the
                provided `features` array
        """
        

        self._check_input(features)
    
        predictions = []
        for i in range(features.shape[0]):
         curr_feature = features[i]
         prediction = self.predict_helper(curr_feature, self.tree)
         predictions.append(prediction)
    
        return np.array(predictions).reshape(-1, 1)
    
    
    

def gini_impurity(labels):
    if len(labels) == 0:
        return 0
    
    labels_i, counts = np.unique(labels, return_counts=True)
    p_i = counts / len(labels)
    
    gini = 1 - np.sum(p_i ** 2)
    
    return gini

def information_gain(features, attribute_index, labels):
    """
    Information gain is how a decision tree makes decisions on how to create
    split points in the tree. For this implementation, we will actually use
    "purity gain" which is slightly different than what you may find in
    other writeups about the ID3 algorithm.

    Whenever we split our decision tree, we want to choose that split so that
    the resulting tree has lower Gini impurity than the previous tree without
    that split. Gini impurity (also known as Gini's diversity index) measures
    "how often a randomly chosen element of a set would be incorrectly labeled
    if it were labeled randomly and independently according to the distribution
    of labels in the set."
    See: https://en.wikipedia.org/wiki/Decision_tree_learning#Gini_impurity

    Suppose we have datapoints S and labels L and we are considering splitting
    on attribute A. If A is a binary attribute (it only takes values 0 and 1),
    we will split such that the 0s go to the left and the 1s go to the right.
    If A is continuous, we will split so that A values less than or equal to
    the median go to the left, and A values greater than the median go to the
    right.

    Hint: you may want to use src.numpy_practice.is_binary!

    We'll split the entire dataset S into two subsets:

    For binary A: S(A == 0) and S(A == 1)
    For continuous A: S(A <= m) and S(A > m), where m is the median of A in S.

    Together, the two subsets make up S. If the attribute A were perfectly
    correlated with the label of each data point in S, then all points in a
    given subset will have the same class, and our tree will have 0 impurity,
    because randomly labeling elements would still give them all the same
    (correct) label, so nothing would be incorrectly labeled.

    Clearly, in this case, we want something that captures that A is a good
    attribute to use in the decision tree. This something is information gain.
    For binary A, this is:

        IG(S, A) = GiniImpurity(S)
                  - Size(S(A=1)) / Size(S) * GiniImpurity(S(A=1))
                  - Size(S(A=0)) / Size(S) * GiniImpurity(S(A=0))

    Where Size(S) is the total number of examples, Size(A=a) is the number of
    examples where attribute A takes value a, and `GiniImpurity(S)` is defined
    as above.

    Hint: you may want to write a helper function to implement GiniImpurity.
          Look at the Wikipedia article linked above for a simple formula.

    Hint: if Size(S(A=a)) is 0, you can assume GiniImpurity(S(A=a)) is 0.

    Args:
        features (np.array): numpy array containing features (attributes) for
            each example.
        attribute_index (int): which column of features to use
        labels (np.array): array with labels corresponding to each example.

    Returns:
        information_gain (float): information (purity) gain if the features
            were split on the attribute_index.
    """

    attribute_values = features[:, attribute_index]
    
    if is_binary(attribute_values):
        split = 0.5
    else:
        split = np.median(attribute_values)
    
    left = attribute_values <= split
    right = attribute_values > split
    
    left_labels = labels[left]
    right_labels = labels[right]
    
    init_gini = gini_impurity(labels)
    left_gini = gini_impurity(left_labels)
    right_gini = gini_impurity(right_labels)
    
    final_gini = (len(left_labels) / len(labels)) * left_gini + (len(right_labels) / len(labels)) * right_gini
    info_gain = init_gini - final_gini
    
    return info_gain



if __name__ == '__main__':
    # Manually construct a simple decision tree and visualize it
    attribute_names = ['Outlook', 'Temp']
    decision_tree = DecisionTree(attribute_names=attribute_names)
    root = Node(
        attribute_name="Outlook", attribute_index=0,
        split_value=0.5, branches=[])

    left = Node(
        attribute_name="Temp", attribute_index=1,
        split_value=0.5, branches=[])

    left_left = Node(
        attribute_name=None, attribute_index=None,
        return_value=1, branches=[])

    left_right = Node(
        attribute_name=None, attribute_index=None,
        return_value=0, branches=[])

    right = Node(
        attribute_name=None, attribute_index=None,
        return_value=1, branches=[])

    left.branches = [left_left, left_right]
    root.branches = [left, right]
    decision_tree.tree = root

    decision_tree.visualize()
    # This call should output:
    # 0:  if Outlook <= 0.5:
    # 1:    if Temp <= 0.5:
    # 2:      Predict 1
    # 1:    else:
    # 2:      Predict 0
    # 0:  else:
    # 1:    Predict 1

    features = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    print(decision_tree.predict(features))
    # This should return array([1, 0, 1, 1])

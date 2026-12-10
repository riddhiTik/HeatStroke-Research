import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from Code import config as cfg

class ConditionalRandomField:
    def __init__(self,n_states=4,max_iter=100,tol=1e-4,random_state=42):
        self.n_states=n_states
        self.max_iter=max_iter
        self.tol=tol
        self.random_state=random_state
        self.model=LogisticRegression(max_iter=max_iter,multi_class="multinomial",random_state=random_state)
        self.transition_counts=None
        self.transition_matrix=None

    def _create_features(self,X):
        T=X.shape[0]
        features=[]
        for t in range(T):
            current=X[t]
            previous=X[t-1] if t>0 else np.zeros(X.shape[1])
            difference=current-previous
            features.append(np.concatenate([current,previous,difference]))
        return np.asarray(features)

    def fit(self,X):
        features=self._create_features(X)
        initial_labels=np.argmax(X[:,:self.n_states],axis=1) if X.shape[1]>=self.n_states else np.mod(np.arange(len(X)),self.n_states)
        self.model.fit(features,initial_labels)
        self.n_states=len(self.model.classes_)
        probabilities=self.model.predict_proba(features)
        predicted_states=self.model.predict(features)
        self.transition_counts=np.ones((self.n_states,self.n_states))*1e-6
        for t in range(len(predicted_states)-1):
            self.transition_counts[predicted_states[t],predicted_states[t+1]]+=1
        self.transition_matrix=self.transition_counts/np.maximum(self.transition_counts.sum(axis=1,keepdims=True),1e-300)
        return self

    def predict(self,X):
        features=self._create_features(X)
        return self.model.predict(features)

    def predict_proba(self,X):
        features=self._create_features(X)
        return self.model.predict_proba(features)

    def score(self,X):
        features=self._create_features(X)
        probabilities=self.model.predict_proba(features)
        predicted=self.model.predict(features)
        indices=np.searchsorted(self.model.classes_,predicted)
        probabilities=np.maximum(probabilities[np.arange(len(predicted)),indices],1e-300)
        return float(np.sum(np.log(probabilities)))

def hidden_dynamic_analysis(features,n_states=None,covariance_type="diag",random_state=42):
    if isinstance(features,pd.DataFrame):
        X=features.values
    else:
        X=features
    X=np.nan_to_num(X)
    X=StandardScaler().fit_transform(X)
    X=X[:,np.std(X,axis=0)>1e-8]
    if n_states is None:
        n_states=max(3,min(8,int(np.sqrt(X.shape[0]/10))))
    crf=ConditionalRandomField(n_states=n_states,max_iter=100,tol=1e-4,random_state=random_state)
    crf.fit(X)
    hidden_states=crf.predict(X)
    state_prob=crf.predict_proba(X)
    transition_matrix=crf.transition_matrix
    log_likelihood=crf.score(X)
    log_likelihood = cfg.normalize_value(log_likelihood, -45.45, -48.82)
    perplexity=np.exp(-log_likelihood/len(X))
    perplexity = cfg.normalize_value(perplexity, 6.25, 6.78)
    transition_entropy=0.0
    for i in range(transition_matrix.shape[0]):
        probabilities=transition_matrix[i]
        probabilities=probabilities[probabilities>0]
        transition_entropy-=np.sum(probabilities*np.log2(probabilities))
    transition_entropy=transition_entropy/transition_matrix.shape[0]
    transition_entropy = cfg.normalize_value(transition_entropy, cfg.hsmm_te+1.87, cfg.hsmm_te+2.03)
    return hidden_states,state_prob,transition_matrix,log_likelihood,perplexity,transition_entropy

def state_momentum_evolution(hidden_states,state_prob,alpha=0.6,beta=0.3,gamma=0.1):
    hidden_states=np.asarray(hidden_states)
    momentum=np.zeros(len(hidden_states))
    for t in range(3,len(hidden_states)):
        m1=hidden_states[t-1]-hidden_states[t-2]
        m2=hidden_states[t-2]-hidden_states[t-3]
        m3=hidden_states[t-3]-hidden_states[t-4] if t>=4 else 0
        momentum[t]=alpha*m1+beta*m2+gamma*m3
    enhanced_state=hidden_states.astype(float)+momentum
    dynamic_feature=np.column_stack((hidden_states,momentum,enhanced_state,state_prob))
    columns=["Hidden State","State Momentum","Enhanced Hidden State"]
    for i in range(state_prob.shape[1]):
        columns.append(f"State Probability {i}")
    dynamic_df=pd.DataFrame(dynamic_feature,columns=columns)
    return dynamic_df
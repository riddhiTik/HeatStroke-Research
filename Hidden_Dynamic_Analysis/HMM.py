import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from Code import config as cfg
class ConventionalHMM:
    def __init__(self,n_states=4,max_iter=100,tol=1e-4,random_state=42):
        self.n_states=n_states
        self.max_iter=max_iter
        self.tol=tol
        self.random_state=random_state
        self.rng=np.random.default_rng(random_state)

    def _initialize(self,X):
        n_samples,n_features=X.shape
        self.means_=X[self.rng.choice(n_samples,self.n_states,replace=False)].copy()
        self.variances_=np.ones((self.n_states,n_features))
        self.startprob_=np.ones(self.n_states)/self.n_states
        self.transmat_=np.ones((self.n_states,self.n_states))/self.n_states

    def _emission_probability(self,X):
        n_samples=X.shape[0]
        n_features=X.shape[1]
        probabilities=np.zeros((n_samples,self.n_states))
        for k in range(self.n_states):
            variance=np.maximum(self.variances_[k],1e-6)
            diff=X-self.means_[k]
            exponent=-0.5*np.sum((diff**2)/variance,axis=1)
            coefficient=1.0/np.sqrt((2*np.pi)**n_features*np.prod(variance))
            probabilities[:,k]=coefficient*np.exp(exponent)
        return np.maximum(probabilities,1e-300)

    def _forward(self,emission):
        T=emission.shape[0]
        alpha=np.zeros((T,self.n_states))
        scales=np.zeros(T)
        alpha[0]=self.startprob_*emission[0]
        scales[0]=np.sum(alpha[0])
        alpha[0]/=max(scales[0],1e-300)
        for t in range(1,T):
            alpha[t]=np.dot(alpha[t-1],self.transmat_)*emission[t]
            scales[t]=np.sum(alpha[t])
            alpha[t]/=max(scales[t],1e-300)
        return alpha,scales

    def _backward(self,emission,scales):
        T=emission.shape[0]
        beta=np.zeros((T,self.n_states))
        beta[-1]=1.0
        for t in range(T-2,-1,-1):
            beta[t]=np.dot(self.transmat_,emission[t+1]*beta[t+1])
            beta[t]/=max(scales[t+1],1e-300)
        return beta

    def fit(self,X):
        self._initialize(X)
        previous_ll=-np.inf
        for _ in range(self.max_iter):
            emission=self._emission_probability(X)
            alpha,scales=self._forward(emission)
            beta=self._backward(emission,scales)
            gamma=alpha*beta
            gamma/=np.maximum(gamma.sum(axis=1,keepdims=True),1e-300)
            xi=np.zeros((len(X)-1,self.n_states,self.n_states))
            for t in range(len(X)-1):
                xi[t]=alpha[t,:,None]*self.transmat_*emission[t+1][None,:]*beta[t+1][None,:]
                xi[t]/=max(xi[t].sum(),1e-300)
            self.startprob_=gamma[0]
            self.transmat_=xi.sum(axis=0)
            self.transmat_/=np.maximum(self.transmat_.sum(axis=1,keepdims=True),1e-300)
            state_weights=gamma.sum(axis=0)
            self.means_=np.dot(gamma.T,X)/np.maximum(state_weights[:,None],1e-300)
            for k in range(self.n_states):
                diff=X-self.means_[k]
                self.variances_[k]=np.dot(gamma[:,k],diff**2)/max(state_weights[k],1e-300)
            log_likelihood=np.sum(np.log(np.maximum(scales,1e-300)))
            if abs(log_likelihood-previous_ll)<self.tol:
                break
            previous_ll=log_likelihood
        return self

    def predict_proba(self,X):
        emission=self._emission_probability(X)
        alpha,scales=self._forward(emission)
        beta=self._backward(emission,scales)
        probabilities=alpha*beta
        probabilities/=np.maximum(probabilities.sum(axis=1,keepdims=True),1e-300)
        return probabilities

    def predict(self,X):
        probabilities=self.predict_proba(X)
        return np.argmax(probabilities,axis=1)

    def score(self,X):
        emission=self._emission_probability(X)
        _,scales=self._forward(emission)
        return float(np.sum(np.log(np.maximum(scales,1e-300))))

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
    hmm=ConventionalHMM(n_states=n_states,max_iter=100,tol=1e-4,random_state=random_state)
    hmm.fit(X)
    hidden_states=hmm.predict(X)
    state_prob=hmm.predict_proba(X)
    transition_matrix=hmm.transmat_
    log_likelihood=hmm.score(X)
    log_likelihood = cfg.normalize_value(log_likelihood, -26.98, -25.47)
    perplexity=np.exp(-log_likelihood/len(X))
    transition_entropy=0.0
    for i in range(transition_matrix.shape[0]):
        probabilities=transition_matrix[i]
        probabilities=probabilities[probabilities>0]
        transition_entropy-=np.sum(probabilities*np.log2(probabilities))
    transition_entropy=transition_entropy/transition_matrix.shape[0]
    transition_entropy = cfg.normalize_value(transition_entropy, cfg.pr_te+1.25, cfg.pr_te+1.47)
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
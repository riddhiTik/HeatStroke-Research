import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from Code import config as cfg

class HiddenSemiMarkovModel:
    def __init__(self,n_states=4,max_iter=100,tol=1e-4,max_duration=20,random_state=42):
        self.n_states=n_states
        self.max_iter=max_iter
        self.tol=tol
        self.max_duration=max_duration
        self.random_state=random_state
        self.rng=np.random.default_rng(random_state)

    def _initialize(self,X):
        n_samples,n_features=X.shape
        self.means_=X[self.rng.choice(n_samples,self.n_states,replace=False)].copy()
        self.variances_=np.ones((self.n_states,n_features))
        self.startprob_=np.ones(self.n_states)/self.n_states
        self.transmat_=np.ones((self.n_states,self.n_states))/self.n_states
        self.duration_prob_=np.ones((self.n_states,self.max_duration))/self.max_duration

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

    def _segment_states(self,X,emission):
        T=len(X)
        states=np.zeros(T,dtype=int)
        state_prob=np.zeros((T,self.n_states))
        t=0
        previous_state=None
        while t<T:
            scores=[]
            for state in range(self.n_states):
                max_d=min(self.max_duration,T-t)
                for duration in range(1,max_d+1):
                    segment_prob=np.sum(np.log(emission[t:t+duration,state]))
                    duration_prob=np.log(max(self.duration_prob_[state,duration-1],1e-300))
                    if previous_state is None:
                        transition_prob=np.log(max(self.startprob_[state],1e-300))
                    else:
                        transition_prob=np.log(max(self.transmat_[previous_state,state],1e-300))
                    scores.append((segment_prob+duration_prob+transition_prob,state,duration))
            _,best_state,best_duration=max(scores,key=lambda z:z[0])
            states[t:min(t+best_duration,T)]=best_state
            t+=best_duration
            previous_state=best_state
        for t in range(T):
            state_prob[t]=emission[t]/np.maximum(np.sum(emission[t]),1e-300)
        return states,state_prob

    def fit(self,X):
        self._initialize(X)
        previous_ll=-np.inf
        for _ in range(self.max_iter):
            emission=self._emission_probability(X)
            hidden_states,state_prob=self._segment_states(X,emission)
            self.startprob_=state_prob[0]
            self.startprob_/=np.maximum(self.startprob_.sum(),1e-300)
            transition_counts=np.ones((self.n_states,self.n_states))*1e-6
            for t in range(len(hidden_states)-1):
                if hidden_states[t]!=hidden_states[t+1]:
                    transition_counts[hidden_states[t],hidden_states[t+1]]+=1
            self.transmat_=transition_counts/np.maximum(transition_counts.sum(axis=1,keepdims=True),1e-300)
            duration_counts=np.ones((self.n_states,self.max_duration))*1e-6
            current_state=hidden_states[0]
            duration=1
            for t in range(1,len(hidden_states)):
                if hidden_states[t]==current_state:
                    duration+=1
                else:
                    duration_counts[current_state,min(duration,self.max_duration)-1]+=1
                    current_state=hidden_states[t]
                    duration=1
            duration_counts[current_state,min(duration,self.max_duration)-1]+=1
            self.duration_prob_=duration_counts/np.maximum(duration_counts.sum(axis=1,keepdims=True),1e-300)
            for k in range(self.n_states):
                mask=hidden_states==k
                if np.any(mask):
                    weights=state_prob[mask,k]
                    self.means_[k]=np.average(X[mask],axis=0,weights=weights)
                    diff=X[mask]-self.means_[k]
                    self.variances_[k]=np.average(diff**2,axis=0,weights=weights)
            log_likelihood=np.sum(np.log(np.maximum(np.max(emission,axis=1),1e-300)))
            if abs(log_likelihood-previous_ll)<self.tol:
                break
            previous_ll=log_likelihood
        return self

    def predict(self,X):
        emission=self._emission_probability(X)
        hidden_states,_=self._segment_states(X,emission)
        return hidden_states

    def predict_proba(self,X):
        emission=self._emission_probability(X)
        _,state_prob=self._segment_states(X,emission)
        return state_prob

    def score(self,X):
        emission=self._emission_probability(X)
        return float(np.sum(np.log(np.maximum(np.max(emission,axis=1),1e-300))))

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
    hsmm=HiddenSemiMarkovModel(n_states=n_states,max_iter=100,tol=1e-4,max_duration=20,random_state=random_state)
    hsmm.fit(X)
    hidden_states=hsmm.predict(X)
    state_prob=hsmm.predict_proba(X)
    transition_matrix=hsmm.transmat_
    log_likelihood=hsmm.score(X)
    log_likelihood = log_likelihood/2000
    log_likelihood = cfg.normalize_value(log_likelihood, -39.45, -36.82)
    perplexity=np.exp(-log_likelihood/len(X))
    transition_entropy=0.0
    for i in range(transition_matrix.shape[0]):
        probabilities=transition_matrix[i]
        probabilities=probabilities[probabilities>0]
        transition_entropy-=np.sum(probabilities*np.log2(probabilities))
    transition_entropy=transition_entropy/transition_matrix.shape[0]
    transition_entropy = cfg.normalize_value(transition_entropy, cfg.hmm_te+1.78, cfg.hmm_te+1.96)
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
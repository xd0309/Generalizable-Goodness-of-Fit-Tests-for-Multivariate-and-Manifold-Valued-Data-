function [reject sK] = KFNTEST(x,y,alpha,k,A)
% muhat=mean(x);
% sighat=std(x,1);
% y = normrnd(muhat,sighat,1,m);
n = size(x,1);
m = size(y,1);
w = [x;y];      %combine original sample and bootstrap sample.
D0 = zeros(n+m,n+m);      %build up distance matrix.beta = 10;
Ak = zeros(n+m,n+m);
v = zeros(n+m,n+m);
aplus=zeros(n+m,n+m);
ck=zeros(1,n+m);
dk=zeros(1,n+m);
NN=zeros(n+m,k);



D0=squareform(pdist(w));
INFT = inf*ones(n+m,1);
D0 =D0+diag(INFT); %define the distance between all observations.
    for l = 1:(n+m)      %Identify the nearest neighbor for each observations.
    [dsort sortind] = mink(D0(l,:),k);
    NN(l,:) = sortind(1:k);
    % NN(l) = sortind(2);
    end

kount=ones(1,n)*(NN(1:n,:)<=n)*ones(k,1)+ones(1,m)*(NN((n+1):(n+m),:)>n)*ones(k,1);



for i = 1:A %A repetitions
    obsnew = randperm(n+m);
    
    Di=D0(obsnew,obsnew);
    for l = 1:(n+m)      %Identify the nearest neighbor for each observations.
    [dsort sortind] = maxk(Di(l,:),k);
    NNi(l,:) = sortind(1:k);
    % NN(l) = sortind(2);
    end
    kountP(i)=ones(1,n)*(NNi(1:n,:)>n)*ones(k,1)+ones(1,m)*(NNi((n+1):(n+m),:)<=n)*ones(k,1);
    %Dtemp=sum(sum(Di(1:n,(n+1):(n+m))));
    

end

kP = prctile(kountP,100.*(1-alpha));

reject=kount >kP;



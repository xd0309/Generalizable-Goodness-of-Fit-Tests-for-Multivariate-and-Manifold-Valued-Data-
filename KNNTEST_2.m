

function [reject sK] = KNNTEST_2(x,y,alpha,k)
n = size(x,3);
m = size(y,3);
for i = 1:n
xnorm(i) = norm(x(:,:,i),"fro");
end
for j = 1:m
ynorm(j) = norm(y(:,:,j),"fro");
end
w = [xnorm ynorm];  
% combine original sample and bootstrap sample.
D0 = zeros(n+m,n+m);      %build up distance matrix.beta = 10;
Ak = zeros(n+m,n+m);
v = zeros(n+m,n+m);
% NN(1,:)=1:(n+m);
aplus=zeros(n+m,n+m);
ck=zeros(1,n+m);
dk=zeros(1,n+m);
NN=zeros(n+m,k);

D0=squareform(pdist(w')); %define the distance between all observations.

for l = 1:(n+m)      %Identify the nearest neighbor for each observations.
    [dsort sortind] = mink(D0(l,:),k+1);
    NN(l,:) = sortind(2:(k+1));
    % NN(l) = sortind(2);
end 


%NN(1,:)=1:(n+m);
% for L = 1:(n+m)      %Identify the nearest neighbor for each observations.
%     [dsort sortind] = sort(D0(L,:));%problem happens here%
%     NN(2,L) = sortind(2);
% end
for ind=1:(n+m)
    for kind=1:k
        Ak(ind,NN(ind,kind),kind)=1;
    end
end
T11=0;
T12=0;
bjk=zeros(n+m,k);
T21=0;
for snd=1:k
    bjk(:,snd)=sum(Ak(:,:,snd),1);
end


T11=0;
T12=0;
T21=0;
T22=0;
for snd=1:k
    for rnd=setdiff(1:k,snd)
        T12=T12+ones(1,n+m)*(Ak(:,:,snd).*Ak(:,:,rnd)')*ones(n+m,1);
        T22=T22+(bjk(:,snd).*bjk(:,rnd))'*ones(n+m,1);
    end
end





Akt=(permute(Ak,[2 1 3]));

T11=ones(1,n+m)*sum(Ak.*Akt,3)*ones(n+m,1);
T21=ones(1,k)*bjk.^2'*ones(n+m,1);
T23=ones(1,n+m)*bjk*ones(k,1);

q = 4*(n-1)*(m-1)/((n+m-2)*(n+m-3));
EL = k*(n*(n-1)+m*(m-1))/(n+m-1);

varLg2 = ((n*m)/(n+m-1))*(q*(k-(2*k^2)/(n+m-1)+T11/(n+m)+T12/(n+m))+(1-q)*(T21/(n+m)+(2*T22)/(n+m)-(2*k*T23)/(n+m)+k^2));%there might be a problem there

%Determine which distribution each NN from. Count the number of times NN is from the same distribution.
kount=ones(1,n)*(NN(1:n,:)<=n)*ones(k,1)+ones(1,m)*(NN((n+1):(n+m),:)>n)*ones(k,1);

sK = (kount-EL)/sqrt(varLg2);

reject= sK > norminv(1-alpha,0,1);
end



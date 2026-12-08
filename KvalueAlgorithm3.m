clear
tic
alpha = 0.05;
k = 10;
n = 99;
j = 3;
B = 10;
reject = zeros(1,100);
s = zeros(1,100);
% mu = 0;
% sig = 1;
x = trnd(5,n,1);
ind = 3;
i = 4;
% y = reshape(x,m,j);
for ind = 1:k
    for i = 1:B
    R = fix(n*rand);
    m = fix(n/j);
    
    if R>m && R<n-m
        y = x(R-m+1:R+m,:);
        x1 = [x(1:R-m,:); x(R+m+1:n,:)];
    elseif R>n-m && R<n
        y = [x(R:n,:); x(1:R+m-n-1,:);x(R-m:R-1,:)];
        x1 = x(R+m-n:R-m-1,:);
    elseif R == m
        y = x(1:n-m);
        x1 = x(n-m+1:n);
    elseif R == n-m
        y = x(m+1:n);
        x1 = x(1:m);
    else
        y = [x(1:R+m,:); x(n-m+R+1:n,:)];
        x1 = x(R+m+1:n-m+R);
    end
%     train = reshape(y,n-j,1);
    muhat = mean(y);
    sighat = cov(y);
    train = normrnd(muhat,sighat,n-m,1);
    [reject(i),s(i)] = KNNTEST(x1,train,alpha,ind);
    end
    
    Sk(ind) = sum(reject);
end
Sk
toc
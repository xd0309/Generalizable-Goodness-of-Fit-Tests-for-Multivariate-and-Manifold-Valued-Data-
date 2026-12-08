clear
tic
alpha = 0.05;
k = 30;
n = 99;
j = 3;
m = fix(n/j);
% mu = 0;
% sig = 1;
x = trnd(2,n,1);
y = reshape(x,m,j);
for ind = 1:k
    R = fix(m*rand);
    T = fix(m/3);
for i = 1:size(y,1)
    if R>T & R<m-T
    z1 = y(R-T:R+T,:);
    elseif R>=m+T
        z1 = y(R-T:R+T,:);
    end
     zr = reshape(z,n-j,1);
    muhat = mean(zr);
    sighat = cov(zr);
    zb = normrnd(muhat,sighat,n-m,1);
    [reject(i) s(i)] = KNNTEST(x1',zb,alpha,ind);
    
end
Sk(ind) = sum(reject);
end
Sk
toc

%%
clear
tic
alpha = 0.05;
k = 30;
n = 99;
j = 3;

% mu = 0;
% sig = 1;
x = trnd(2,n,1);
% y = reshape(x,m,j);
for ind = 1:k
    R = fix(n*rand);
    m = fix(n/j);
    
    if R>m && R<n-m
        y = x(R-m+1:R+m,:);
        x1 = [x(1:R-m,:); x(R+m+1:n,:)];
    elseif R>=n-m && R<=n
        y = [x(R:n,:); x(1:R+m-n-1,:)];
        x1 = x(R+m-n:R-1,:);
    else
        y = [x(1:R+m,:); x(n-m+R+1:n,:)];
        x1 = x(R+m+1:n-m+R);
    end
%     train = reshape(y,n-j,1);
    muhat = mean(y);
    sighat = cov(y);
    train = normrnd(muhat,sighat,n-m,1);
    [reject s] = KNNTEST(x1,train,alpha,ind);
    
    
    Sk(ind) = sum(reject);
end
Sk
toc
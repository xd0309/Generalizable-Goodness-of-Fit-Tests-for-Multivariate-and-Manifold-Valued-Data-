%develop PSD variable that stays on unit sphere
function [x] = powerspherernd2(mu,kappa,n)

d=size(mu,2);

% Ensure that mu is a point on S^(d-1)
mu=mu/norm(mu);

x0=normrnd(0,1,n,d-1);% Should X be a uniform random variable? 
v=x0./vecnorm(x0,2,2);

% Generate T as affine transform of Beta
a=(d-1)/2+kappa;
b=(d-1)/2;

z=betarnd(a,b,n,1);

t=2*z-1;

% Combine U and T appropriately to generate X
I=eye(d);

x=zeros(n,d);
y=zeros(n,d);

uhat=(I(1,:)-mu)';
u=uhat/norm(uhat);

for ind=1:n
    y(ind,:)=[t(ind) sqrt(1-t(ind).^2)*v(ind,:)];
    x(ind,:)=((I-2*u*u')*y(ind,:)')';
end


xnorm=vecnorm(x,2,2);

x=x./xnorm;
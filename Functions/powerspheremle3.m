function [muhat,khat] = powerspheremle3(x)

[q n d]=size(x);

% Find MLE for mu using simple iterations

xbar=mean(x);


muh(1,:)=xbar/norm(xbar(1,:,:));

hm=zeros(1,d);

const=.001;

for ind=1:n
hm=hm+const*x(ind,:)/(1+muh(1,:)*x(ind,:)');
end
hm=hm+muh(1,:);
muh(2,:)=hm/norm(hm);

knd=2;
while (norm(muh(knd,:)-muh(knd-1,:)) >.01 && knd<3000)
    
    hm=zeros(1,d);
    for ind=1:n
        hm=hm+const*x(ind,:)/(1+muh(knd,:)*x(ind,:)');
    end
    hm=hm+muh(knd,:);
    hm=hm/norm(hm);
    muh(knd+1,:)=hm;
    knd=knd+1;
end

muhat=muh(knd,:);


% Find MLE for k using Newton-Raphson

kh=0;


sumlog=0;
for ind=1:n
    sumlog=sumlog+log(1+muhat*x(ind,:)');
end

kh(1)=(norm(xbar)^2-muhat*xbar')/norm(xbar-muhat)^2*(1-d);

% Checks to make sure that kappa estimate is valid
if kh(1)<0
    muhat=muh(knd-2,:);
    
    sumlog=0;
    for ind=1:n
        sumlog=sumlog+log(1+muhat*x(ind,:)');
    end
    
    kh(1)=(norm(xbar)^2-muhat*xbar')/norm(xbar-muhat)^2*(1-d);
end




fk=(-n*log(2) + n*psi(kh(1)+d-1) - n*psi(kh(1)+(d-1)/2) + sumlog);
fkp=n*psi(1,kh(1)+d-1)-n*psi(1,kh(1)+(d-1)/2);

kh(2)=-fk/fkp+kh(1);


knd=2;
while (norm(kh(knd)-kh(knd-1)) >.0001 && knd<10000)
    
    fk=(-n*log(2) + n*psi(kh(knd)+d-1) - n*psi(kh(knd)+(d-1)/2) + sumlog);
    fkp=n*psi(1,kh(knd)+d-1)-n*psi(1,kh(knd)+(d-1)/2);
    
    kh(knd+1)=-fk/fkp+kh(knd);
    
    knd=knd+1;
end

khat=kh(end);
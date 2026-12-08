function [a1 mu1 sig1 a2 mu2 sig2 Q] = EMMG(Y, E, a1, mu1, sig1, a2, mu2, sig2)

m=1;
n=size(Y,2);
%E=0.0001;
%a1=.5;
%mu1=0;
%sig1=1;
%a2=.5;
%mu2=5;
%sig2=.5;
%Q=0;

P=@HW62;

% Create the p1 and p2 vectors

for i=1:n
    p1(i)=P(Y(i),a1(m),mu1(m),sig1(m),a2(m),mu2(m),sig2(m));
    p2(i)=P(Y(i),a2(m),mu2(m),sig2(m),a1(m),mu1(m),sig1(m));
end


% Increment a1 and a2

a1(m+1)=sum(p1)/n;
a2(m+1)=sum(p2)/n;


% Increment mu1 and mu2

mu1(m+1)=Y*p1'/sum(p1);
mu2(m+1)=Y*p2'/sum(p2);


% Increment sig1 and sig2

sig1(m+1)=sqrt((Y-mu1(m+1)).*(Y-mu1(m+1))*p1'/sum(p1));
sig2(m+1)=sqrt((Y-mu2(m+1)).*(Y-mu2(m+1))*p2'/sum(p2));



qs=0;
for i=1:n
    qs=qs+log(a1(m+1)*normpdf(Y(i),mu1(m+1),sig1(m+1)))*p1(i);
    qs=qs+log(a2(m+1)*normpdf(Y(i),mu2(m+1),sig2(m+1)))*p2(i);
end
Q(m)=qs;


m=m+1;

% Create the p1 and p2 vectors

for i=1:n
    p1(i)=P(Y(i),a1(m),mu1(m),sig1(m),a2(m),mu2(m),sig2(m));
    p2(i)=P(Y(i),a2(m),mu2(m),sig2(m),a1(m),mu1(m),sig1(m));
end


% Increment a1 and a2

a1(m+1)=sum(p1)/n;
a2(m+1)=sum(p2)/n;


% Increment mu1 and mu2

mu1(m+1)=Y*p1'/sum(p1);
mu2(m+1)=Y*p2'/sum(p2);


% Increment sig1 and sig2

sig1(m+1)=sqrt((Y-mu1(m+1)).*(Y-mu1(m+1))*p1'/sum(p1));
sig2(m+1)=sqrt((Y-mu2(m+1)).*(Y-mu2(m+1))*p2'/sum(p2));



qs=0;
for i=1:n
    qs=qs+log(a1(m+1)*normpdf(Y(i),mu1(m+1),sig1(m+1)))*p1(i);
    qs=qs+log(a2(m+1)*normpdf(Y(i),mu2(m+1),sig2(m+1)))*p2(i);
end
Q(m)=qs;








%for m=2:5
while(abs(Q(m)-Q(m-1))>E)
    m=m+1;
    
    
    for i=1:n
        p1(i)=P(Y(i),a1(m),mu1(m),sig1(m),a2(m),mu2(m),sig2(m));
        p2(i)=P(Y(i),a2(m),mu2(m),sig2(m),a1(m),mu1(m),sig1(m));
    end


% Increment a1 and a2

    a1(m+1)=sum(p1)/n;
    a2(m+1)=sum(p2)/n;


% Increment mu1 and mu2

    munum1=0;
    munum2=0;
    for i=1:n
        munum1=munum1+Y(i)*p1(i);
        munum2=munum2+Y(i)*p2(i);
    end

    mu1(m+1)=munum1/sum(p1);
    mu2(m+1)=munum2/sum(p2);


% Increment sig1 and sig2

    signum1=0;
    signum2=0;
    for i=1:n
        signum1=signum1+(Y(i)-mu1(m+1))^2*p1(i);
        signum2=signum2+(Y(i)-mu2(m+1))^2*p2(i);
    end

    sig1(m+1)=sqrt(signum1/sum(p1));
    sig2(m+1)=sqrt(signum2/sum(p2));



    qs=0;
    for i=1:n
        qs=qs+log(a1(m+1)*normpdf(Y(i),mu1(m+1),sig1(m+1)))*p1(i);
        qs=qs+log(a2(m+1)*normpdf(Y(i),mu2(m+1),sig2(m+1)))*p2(i);
    end
    Q(m)=qs;


end


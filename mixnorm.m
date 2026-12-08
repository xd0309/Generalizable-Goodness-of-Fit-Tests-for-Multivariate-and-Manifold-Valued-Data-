function [Y] = mixnorm(a1,Mu1,Mu2,Sig1,Sig2,m)
Y = zeros(1,m);
for ind = 1:m
    if rand <= a1
        Y(1,ind) = normrnd(Mu1,Sig1);
    else
        Y(1,ind) = normrnd(Mu2,Sig2);
    end
end
end
function [reject, Eorigin, E] = etest_new(x,y,A,alpha)
%Get original E stat
n = size(x,1); %size of original sample
m = size(y,1); %size of simulation sample
w = [x;y]; %combine two samples
D = zeros(n+m,n+m);%Get distances between every observation
% for i = 1:n+m
%     for j = i+1:n+m
%         D(i,j) = abs(w(i)-w(j));
%     end
% end
D=squareform(pdist(w));
% D=D+D';



Dsum = sum(sum(D)); 
Dx = D(1:n,1:n);%Get distances between original sample
Dxsum = sum(sum(Dx)); 
Dy = D(n+1:n+m,n+1:n+m);%Get distances between simulation sample
Dysum = sum(sum(Dy)); 
Dxysum = (Dsum-Dxsum-Dysum)/2; %distances between original sample and simulation sample
Eorigin = 2.*Dxysum/(m.*n)-Dxsum/(n.^2)-Dysum/(m.^2); %original E stat

%Permutation part
Eperm=zeros(A,1);
%obsnew = zeros(A,1);
for i = 1:A %A reputations
    obsnew = randperm(n+m);
    
    Di=D(obsnew,obsnew);
    
    %Dtemp=sum(sum(Di(1:n,(n+1):(n+m))));
    
    Dsumi = sum(sum(Di));
    Dxi = Di(1:n,1:n);%Get distances between original sample
    Dxsumi = sum(sum(Dxi));
    Dyi = Di(n+1:n+m,n+1:n+m);%Get distances between simulation sample
    Dysumi = sum(sum(Dyi));
    Dxysumi = (Dsumi-Dxsumi-Dysumi)/2;
    Eperm(i) = 2.*Dxysumi/(m.*n)-Dxsumi/(n.^2)-Dysumi/(m.^2);%permutation E stats
end

%Construct permutation distribution and test
E = prctile(Eperm,100.*(1-alpha));

reject=Eorigin >E;

% if Eorigin > prctile(E,95)
%     reject = 1;
% else
%     reject = 0;
% end
end


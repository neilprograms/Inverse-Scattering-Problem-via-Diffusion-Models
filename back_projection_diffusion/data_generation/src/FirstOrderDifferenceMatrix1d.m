function Dx=FirstOrderDifferenceMatrix1d(nx,h,order)
% order is for the order of accuracy (number of points used is order+1)

Dx=spdiags(repmat(FDweights(order/2,0:order,1).'/h,nx,1),-(order/2):(order/2),nx,nx);
% stencil calculation for interior rows
for i=1:((order/2)-1)
    % can't use a central difference stencil at boundary rows, must use a one-sided
    % backward or forward stencil
    weights=FDweights(i,0:order+2,1).'/h;
    Dx(i,1:order+2)=weights(2:end);

    weights=FDweights(order+2-i,0:order+2,1).'/h;
    Dx(end-(i-1),(end-(order+1)):end)=weights(1:end-1);
end
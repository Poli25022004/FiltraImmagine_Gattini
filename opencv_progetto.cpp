#define _CRT_SECURE_NO_WARNINGS
#include <opencv2/opencv.hpp>
#include <iostream>

using namespace std;
using namespace cv;

Mat resizeFixed(const Mat& img, int width, int height) {
    Mat dst;
    resize(img, dst, Size(width, height));
    return dst;
}

void addLabel(Mat& img, const string& label) {
    int font = FONT_HERSHEY_SIMPLEX;
    double scale = 0.6;
    int thickness = 1;
    int baseline = 0;
    Size textSize = getTextSize(label, font, scale, thickness, &baseline);
    rectangle(img, Point(0, 0), Point(textSize.width, textSize.height + 5), Scalar(0, 0, 0), FILLED);
    putText(img, label, Point(0, textSize.height), font, scale, Scalar(255, 255, 255), thickness);
}

int main() {
    Mat img = imread("C:/Users/Paola Di Matteo/Desktop/gatti.jpg");
    if (img.empty()) return -1;

    int maxRow = min(150, img.rows);
    int maxCol = min(150, img.cols);
    for (int i = 50; i < maxRow; i++)
        for (int j = 50; j < maxCol; j++)
            img.at<Vec3b>(i, j) = Vec3b(0, 0, 255);

    Mat gray, binary;
    cvtColor(img, gray, COLOR_BGR2GRAY);
    threshold(gray, binary, 0, 255, THRESH_BINARY_INV + THRESH_OTSU);

    Mat dist, dist8u, markers;
    distanceTransform(binary, dist, DIST_L2, 5);
    normalize(dist, dist, 0, 1.0, NORM_MINMAX);
    threshold(dist, dist, 0.4, 1.0, THRESH_BINARY);
    dist.convertTo(dist8u, CV_8U);

    vector<vector<Point>> contours_markers;
    findContours(dist8u, contours_markers, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    markers = Mat::zeros(dist.size(), CV_32S);
    for (int i = 0; i < contours_markers.size(); i++)
        drawContours(markers, contours_markers, i, Scalar(i + 1), -1);

    watershed(img, markers);

    Mat watershed_result = img.clone();
    for (int r = 0; r < markers.rows; r++)
        for (int c = 0; c < markers.cols; c++)
            if (markers.at<int>(r, c) == -1)
                watershed_result.at<Vec3b>(r, c) = Vec3b(0, 0, 255);

    Mat blur_gray, edges;
    GaussianBlur(gray, blur_gray, Size(5, 5), 0);
    Canny(blur_gray, edges, 50, 150);

    Mat hsv_mask, mask_result;
    cvtColor(img, hsv_mask, COLOR_BGR2HSV);
    inRange(hsv_mask, Scalar(0, 100, 100), Scalar(10, 255, 255), hsv_mask);
    Mat kernel = getStructuringElement(MORPH_RECT, Size(5, 5));
    morphologyEx(hsv_mask, mask_result, MORPH_OPEN, kernel);

    circle(img, Point(500, 400), 50, Scalar(255, 0, 0), -1);

    vector<vector<Point>> contours_shapes;
    vector<Vec4i> hierarchy;
    findContours(edges, contours_shapes, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    for (auto c : contours_shapes) {
        if (contourArea(c) > 100) {
            drawContours(img, vector<vector<Point>>{c}, -1, Scalar(0, 255, 0), 2);

            vector<Point> approx;
            approxPolyDP(c, approx, 0.02 * arcLength(c, true), true);

            string shape;
            if (approx.size() == 3) shape = "Triangolo";
            else if (approx.size() == 4) shape = "Rettangolo";
            else shape = "Cerchio";

            Moments M = moments(c);
            int cx = (M.m00 != 0) ? int(M.m10 / M.m00) : 0;
            int cy = (M.m00 != 0) ? int(M.m01 / M.m00) : 0;
            putText(img, shape, Point(cx, cy), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255, 0, 0), 2);
        }
    }

    Mat gray3c, blur3c, edges3c, mask3c;
    cvtColor(gray, gray3c, COLOR_GRAY2BGR);
    cvtColor(blur_gray, blur3c, COLOR_GRAY2BGR);
    cvtColor(edges, edges3c, COLOR_GRAY2BGR);
    cvtColor(mask_result, mask3c, COLOR_GRAY2BGR);

    Mat smallOriginal = resizeFixed(img, 500, 400);
    Mat smallGray = resizeFixed(gray3c, 500, 400);
    Mat smallBlur = resizeFixed(blur3c, 500,400);
    Mat smallEdges = resizeFixed(edges3c,500, 400);
    Mat smallMask = resizeFixed(mask3c, 500, 400);
    Mat smallWatershed = resizeFixed(watershed_result, 500, 400);

    addLabel(smallOriginal, "Forme Riconosciute");
    addLabel(smallGray, "Grigio");
    addLabel(smallBlur, "Sfocatura");
    addLabel(smallEdges, "Contorni");
    addLabel(smallMask, "Rosso");
    addLabel(smallWatershed, "contorno Rosso");

    Mat row1, row2, dashboard;
    vector<Mat> row1_vec = { smallOriginal, smallGray, smallBlur };
    vector<Mat> row2_vec = { smallEdges, smallMask, smallWatershed };
    hconcat(row1_vec, row1);
    hconcat(row2_vec, row2);
    vconcat(row1, row2, dashboard);

    imshow("Dashboard", dashboard);

    waitKey(0);
    destroyAllWindows();

    return 0;
}
